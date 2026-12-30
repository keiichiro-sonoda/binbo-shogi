#!/usr/bin/env python3
"""A copy for the public repository of the tool that was run (only this text differs; it reads the copies
beside it, so its `check` does not take the record of the finished build).

Task 334 (reports/task334_avg_full.md): the training file of the full-size run with the averaged teacher, every row of
full_thin.bin (3,197,210,834 rows) in its order, the same rows in the same order as the adopted eval's file (Task 313's
dk_full.bin), only the score differing:

    AV  make_t328.av_scores(d, a): rint(((d + a) / 2) / 1.75) (round half to even), |d| >= 30000 (mate) keeps d;
        d = DL Suisho 15b's raw value (work/relabel_dl15b r1 / r2, 640 parts), a = clip(rint(600 z), +-30000)
        (make_t328.to_a), z = the AobaZero 2025 value

z by the row's residue (position hash mod 8), each part's rows of a residue in full_thin.bin's order:

    0      Task 328's relabel, work/task328/relabel (make_t328.z_parts checks it)
    1 - 5  Task 331's at home, work/task331/relabel/res<R> (relabel_aoba_res.res_done; its post-run record
           work/task331/inspect_res<R>.json must be a PASS of today's done.json; Task 328's value fingerprint)
    6      Kaggle 441 parts + home 199 parts: work/task331/fill6/res6_manifest.json (fill_res6_home.verify_manifest)
    7      Kaggle, work/task331_kaggle/out (fill_res6_home.kaggle_parts with residue 7, all 640 parts)
    the Kaggle runs' settings (6 and 7) must name Task 328's model, value code, input, batch, scale and clamp

Every part of every residue is checked again where it is used (rows = counts.json's, the selected rows' sha256, the DL
part's sha256, the z file's sha256). Every row must pass full.json's keep rule. While writing, three hashes tie the file
to the reviewed ones (nothing extra is read for them):

    the DK rows (the same rows with make_t311.scaled(d)) hash to dk_full.bin's sha256 (72017a94...): the rows, their
      order and d are the adopted eval's; the file written differs from it in the two score bytes only
    the AV rows of residues 0 and 1 hash to Task 332's av.bin (3419272f...), those of residue 0 to Task 328's (68daceb3...)

Written as av_full.part in OUT_DIR (a link to the external disk), fsync'd, dropped from the page cache, named av_full.bin,
then read back once by trainer/psv_block_stamp.make, which gives both the whole sha256 (must be what was written) and
the 16 MiB block list the trainer checks each range with (--psv-block-stamps; reports/psv_block_stamp.md), and last the
record work/task334/data.json. Without the record nothing is finished: the next build removes the leftovers and starts
again (one build at a time: a lock). An existing record stops it. Nothing else is written, changed or removed.

    source scripts/env.sh
    $VENV_PY -I experiments/avg_teacher/make_t334.py selftest          # made-up data, seconds
    nice -n 19 taskset -c 16-19 $VENV_PY -I experiments/avg_teacher/make_t334.py probe   # 4 real parts, no writing
    nice -n 19 taskset -c 16-19 $VENV_PY -I experiments/avg_teacher/make_t334.py build   # once, CPU, 2-3.5 h
    $VENV_PY -I experiments/avg_teacher/make_t334.py check             # the record, sizes and this code (no big read)
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "teacher_dl"))
import make_t311 as mt  # noqa: E402
import make_t328 as m8  # noqa: E402  (to_a, av_scores, z_parts; never modified)
import relabel_aoba_res as rr  # noqa: E402  (res_done, settings_fp, value_fp, parts_list_sha; read only)
import fill_res6_home as f6  # noqa: E402  (verify_manifest, kaggle_parts; read only)

_spec = importlib.util.spec_from_file_location("psv_block_stamp", ROOT / "trainer/psv_block_stamp.py")
pbs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pbs)

np.seterr(over="ignore")
DATA = mt.DATA
HOME_RES = (1, 2, 3, 4, 5)
Z0 = DATA / "work/task328/relabel"
Z_HOME = DATA / "work/task331/relabel"                 # res1 .. res5
INSPECT = DATA / "work/task331"                        # inspect_res<R>.json
QUAR = DATA / "work/task331/quarantine"                # res<R>
MANIFEST6 = DATA / "work/task331/fill6/res6_manifest.json"
K6 = DATA / "work/task331_kaggle/res6/out"
K7 = DATA / "work/task331_kaggle/out"
COUNTS = DATA / "work/task331/counts.json"
OUT_DIR = DATA / "work/task334/data"                   # a link to the external disk
OUT, PART = "av_full.bin", "av_full.part"
RECORD = DATA / "work/task334/data.json"               # beside the link, not in the data's directory (its mtime is stamped)
BLOCKS = DATA / "work/task334/av_full.blocks.json"
ROWS = 3_197_210_834
TOTALS = (399_648_336, 399_666_616, 399_639_427, 399_646_058, 399_665_871, 399_626_898, 399_663_929, 399_653_699)
DK_FULL = DATA / "work/task313/data/dk_full.bin"       # read by `probe` only
AV_R01 = DATA / "work/task332/data8/av.bin"            # read by `probe` only
TIES = {"dk_full": "72017a94873f103a66baeff68fa211b5ee21a6c2aea558a9b119173465136352",    # Task 313
        "av_r01": "3419272fc3eb6007fdf918dff960eb735b5173b5f1aff8f1474f9bc900808e9f",     # Task 332's 8-hundred-million
        "av_r0": "68daceb3d7b52194030848d9871b715ce38a769bc29ea364d24f83764e0bc576"}      # Task 328's
FREE_MARGIN = 10 * 2 ** 30
PROBE_PARTS = (0, 215, 262, 639)                       # r1 and r2, residue 6 from Kaggle (0, 262) and home (215, 639)


def stop(msg):
    raise SystemExit(f"MAKE_T334: {msg}")


def own_code():
    files = {n: HERE / n for n in ("make_t334.py", "make_t328.py", "relabel_aoba_res.py", "relabel_aoba.py",
                                   "aoba_probe.py", "fill_res6_home.py", "kaggle/kaggle_relabel_aoba.py")}
    files["make_t311.py"] = HERE.parent / "teacher_dl/make_t311.py"
    files["psv_block_stamp.py"] = ROOT / "trainer/psv_block_stamp.py"
    return {n: mt.sha_file(p) for n, p in files.items()}


# ---------------------------------------------------------------- the sources
def counts_of(path, parts):
    c = rr.read_json(path) or {}
    pc = c.get("per_part")
    if c.get("parts_list_sha256") != rr.parts_list_sha(parts) or not isinstance(pc, list) or len(pc) != len(parts):
        stop(f"{path} is not of these parts (or unreadable)")
    for (_, _, _, rec), x in zip(parts, pc):
        if len(x) != mt.MOD or sum(x) != rec["rows"]:
            stop("counts.json's part sums are not the parts' rows")
    return pc


def tree_mtime(p):
    p = Path(p)
    return max([p.stat().st_mtime] + [q.stat().st_mtime for q in p.rglob("*")])


def home_problems(r, zdir, n_parts, total, want_vfp, inspect_path, quar):
    """Why Task 331's home residue r is not complete and inspected; [] if it is (make_t332.res1_problems for any r:
    PASS only, the record about today's done.json, no newer quarantine, res_done, Task 328's value)."""
    bad = []
    ins, done = rr.read_json(inspect_path) or {}, rr.read_json(Path(zdir) / "done.json") or {}
    if ins.get("verdict") != "PASS" or ins.get("rows") != total or ins.get("problems") != []:
        bad.append(f"{inspect_path}: not a PASS with {total} rows")
    if not ins.get("parts_sha256") or any(ins.get(k) != done.get(k) for k in ("parts_sha256", "settings_fp")):
        bad.append(f"{inspect_path}: not about today's done.json")
    if Path(quar).exists() and tree_mtime(quar) > Path(inspect_path).stat().st_mtime:
        bad.append(f"{quar}: a quarantine newer than {inspect_path}")
    ok, probs = rr.res_done(zdir, r, n_parts, total)
    if not ok:
        bad.append(f"residue {r} not done: {probs[:3]}")
    run = rr.read_json(Path(zdir) / "run.json") or {}
    v = rr.value_of(run) or {}
    if (v.get("model_sha256"), v.get("plan_sha256"), v.get("scale"), v.get("clamp"), run.get("residue")) != \
            (m8.AOBA_MODEL_SHA, m8.AOBA_PLAN_SHA, m8.SCALE, m8.CLAMP, r):
        bad.append(f"residue {r}'s run.json: model / plan / scale / clamp / residue")
    if not want_vfp or rr.value_fp(run) != want_vfp:
        bad.append(f"residue {r}'s value fingerprint {rr.value_fp(run)} is not Task 328's {want_vfp}")
    return bad


KAGGLE_KEYS = ("model_sha256", "value_code_sha256", "input", "batch", "scale", "clamp", "keep", "mod")


def kaggle_settings(kdir, v328):
    """The Kaggle runs' settings name Task 328's value but for the engine (built on the runs' own GPU) and the place, and
    the home tool's wrapper (the rows' choice, the inference call, the writing); each file's fp is its settings'."""
    out = {}
    for p in sorted((Path(kdir) / "runs").glob("*.json")):
        x = rr.read_json(p) or {}
        s = x.get("settings") or {}
        diff = [k for k in KAGGLE_KEYS if s.get(k) != v328.get(k)]
        if s.get("wrapper_value_sha256") != rr.WRAPPER_VALUE_SHA:
            diff.append("wrapper_value_sha256")
        if x.get("settings_fp") != rr.h16(s):
            diff.append("settings_fp")
        if diff:
            stop(f"{p}: {diff} are not Task 328's value settings")
        out[p.stem] = dict(engine_sha256=s.get("engine_sha256"), settings_fp=x["settings_fp"])
    if not out:
        stop(f"{kdir}/runs holds no run settings")
    return out


def sources(parts, counts_pc, z0, z_home, inspect_dir, quar, manifest6, k6, k7, t328_run, totals, log=print):
    """[(dir of part g, record of part g) for g] per residue, all checked, and what the record keeps about them."""
    n = len(parts)
    if [sum(c[r] for c in counts_pc) for r in range(mt.MOD)] != list(totals):
        stop("counts.json's residue totals are not the registered ones")
    t328 = json.loads(Path(t328_run).read_text())
    vfp, v328 = rr.value_fp(t328), rr.value_of(t328)
    if vfp is None:
        stop(f"{t328_run}: no value fingerprint")
    z, info = {}, {}
    zrun0, zdone0, recs0 = m8.z_parts(z0, n)
    if zdone0.get("rows") != totals[0] or any("residue" in x for x in recs0):
        stop("residue 0 is not Task 328's relabel")
    z[0] = [(Path(z0), x) for x in recs0]
    info["0"] = dict(dir=str(z0), settings_fp=zrun0["fp"], parts_sha256=zdone0["parts_sha256"])
    for r in HOME_RES:
        d = Path(z_home) / f"res{r}"
        ip = Path(inspect_dir) / f"inspect_res{r}.json"
        bad = home_problems(r, d, n, totals[r], vfp, ip, Path(quar) / f"res{r}")
        if bad:
            stop(f"residue {r}: {bad}")
        z[r] = [(d, json.loads((d / f"z_{g:04d}.json").read_text())) for g in range(n)]
        dj = json.loads((d / "done.json").read_text())
        info[str(r)] = dict(dir=str(d), settings_fp=dj["settings_fp"], parts_sha256=dj["parts_sha256"],
                            inspect_sha256=mt.sha_file(ip))
        log(f"MAKE_T334_SOURCE residue={r} ok parts={n} rows={totals[r]}")
    c6, c7 = [c[6] for c in counts_pc], [c[7] for c in counts_pc]
    man = f6.verify_manifest(manifest6, c6, check_z=False, log=log, n_parts=n)     # the z bytes: where they are used
    if man["rows"] != totals[6]:
        stop("residue 6's manifest rows")
    z[6] = [(Path(e["dir"]), json.loads((Path(e["dir"]) / f"z_{g:04d}.json").read_text()))
            for g, e in enumerate(man["entries"])]
    kaggle6 = [g for g, e in enumerate(man["entries"]) if e["place"] == "kaggle"]
    home6 = {e["settings_fp"] for e in man["entries"] if e["place"] == "home"}
    if man["home"].get("value_fp") != vfp or home6 != {man["home"]["settings_fp"]} or \
            any(Path(man["entries"][g]["dir"]).resolve() != Path(k6).resolve() for g in kaggle6):
        stop("residue 6's manifest: the home part's value or the Kaggle directory")
    info["6"] = dict(manifest=str(manifest6), manifest_sha256=mt.sha_file(manifest6), parts_sha256=man["parts_sha256"],
                     home_parts=n - len(kaggle6), kaggle_parts=len(kaggle6), kaggle_runs=kaggle_settings(k6, v328))
    if {man["entries"][g]["settings_fp"] for g in kaggle6} != {x["settings_fp"] for x in info["6"]["kaggle_runs"].values()}:
        stop("residue 6's Kaggle parts are not of the runs whose settings were checked")
    k = f6.kaggle_parts(k7, c7, parts, residue=7)
    if sorted(k) != list(range(n)):
        stop(f"residue 7 has {len(k)} parts of {n}")
    z[7] = [(Path(k7), k[g]["rec"]) for g in range(n)]
    lst = [[g, k[g]["rec"]["rows"], k[g]["rec"]["kept_sha256"], k[g]["rec"]["z_sha256"]] for g in range(n)]
    info["7"] = dict(dir=str(k7), parts_sha256=hashlib.sha256(json.dumps(lst).encode()).hexdigest(),
                     kaggle_runs=kaggle_settings(k7, v328))
    log(f"MAKE_T334_SOURCES ok residues={sorted(z)} value_fp={vfp} res6 home={n - len(kaggle6)} kaggle={len(kaggle6)}")
    return z, info


def z_of(d, zr, g, run, k, rec, kr, want_rows, residue):
    """Part g's a of one residue, its record and z file checked against the rows selected here."""
    if (zr.get("part"), zr.get("run"), zr.get("run_part"), zr.get("src_lo"), zr.get("rows")) != \
            (g, run, k, rec["src_lo"], len(kr)) or len(kr) != want_rows \
            or zr.get("residue", 0) != residue or zr.get("src_part_sha256") != rec["sha256"] \
            or hashlib.sha256(kr.tobytes()).hexdigest() != zr.get("kept_sha256"):
        stop(f"part {g}: residue {residue}'s rows are not its relabel record's (range, count or sha256)")
    zb = (d / f"z_{g:04d}.f32").read_bytes()
    if hashlib.sha256(zb).hexdigest() != zr.get("z_sha256") or len(zb) != 4 * len(kr):
        stop(f"residue {residue}: z_{g:04d}.f32 is not its record")
    x = np.frombuffer(zb, "<f4")
    if not np.all(np.isfinite(x)):
        stop(f"residue {residue}: z_{g:04d}.f32 holds a non-finite value")
    return m8.to_a(x)


def make_part(g, part, z, counts, keep):
    """One DL part -> (its rows' residues, d, a, the DK rows, the AV rows)."""
    run, k, path, rec = part
    with open(path, "rb") as f:
        raw = f.read()
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if len(raw) != rec["rows"] * mt.REC or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
        stop(f"{path} is not its record (size or sha256)")
    rows = np.frombuffer(raw, np.uint8).reshape(-1, mt.REC)
    t, den = (np.uint64(x) for x in keep)
    if not np.all(mt.third_hash(mt.second_hash(rows)) % den < t):
        stop(f"a row of part {g} fails full.json's keep rule")
    res = (mt.position_hash(rows) % np.uint64(mt.MOD)).astype(np.int64)
    a = np.full(len(rows), np.iinfo(np.int64).min, np.int64)
    for r in range(mt.MOD):
        m = res == r
        d_, zr = z[r][g]
        a[m] = z_of(d_, zr, g, run, k, rec, np.ascontiguousarray(rows[m]), counts[r], r)
    if a.min() < -m8.CLAMP:                              # every row belongs to one residue and got its a
        stop(f"part {g}: a row without an AobaZero value")
    d = mt.scores(rows)
    return res, d, a, mt.with_scores(rows, mt.scaled(d)), mt.with_scores(rows, m8.av_scores(d, a))


class Diff:
    """a against d and AV against DK, per residue (a description: the Kaggle and home residues look alike)."""
    def __init__(self):
        self.n, self.n200, self.flip, self.s = 0, 0, 0, np.zeros(7)

    def add(self, d, a, dk, av):
        d = d.astype(np.int64)
        m = np.abs(d) < m8.MATE
        x, y = a[m].astype(np.float64), d[m].astype(np.float64)
        self.n += int(m.sum())
        self.s += [x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum(), np.abs(x).sum(),
                   np.abs(av[m].astype(np.int64) - dk[m].astype(np.int64)).sum()]
        b = m & (np.abs(d) >= 200)
        self.n200 += int(b.sum())
        self.flip += int(np.sum(np.sign(a[b]) != np.sign(d[b])))

    def out(self):
        n, (sx, sy, sxx, syy, sxy, sax, sdiff) = max(self.n, 1), self.s
        den = ((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2)) ** 0.5
        return dict(rows=self.n, mean_a=sx / n, mean_abs_a=sax / n, corr_a_d=float((sxy / n - sx * sy / n / n) / den) if
                    den > 0 else None, flip_absd200=self.flip / max(self.n200, 1), mean_abs_av_minus_dk=sdiff / n)


# ---------------------------------------------------------------- the build
def check_out(out_dir, need):
    p = Path(out_dir).resolve()
    if str(p).startswith("/mnt/") and not os.path.ismount("/" + "/".join(p.parts[1:3])):
        stop(f"{'/' + '/'.join(p.parts[1:3])} is not mounted; not writing to the boot disk")
    if not p.is_dir():
        stop(f"{out_dir} is not a directory (make the link to the external disk first)")
    free = shutil.disk_usage(p).free
    if free < need + FREE_MARGIN:
        stop(f"{p}: free {free / 2 ** 30:.1f} GiB < {need / 2 ** 30:.1f} GiB + 10 GiB")


def write_json(path, x):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=1), encoding="utf-8")
    os.link(tmp, path)
    os.unlink(tmp)


def build_core(parts, runs_info, full_rec, src, counts_pc, out_dir, record, blocks, totals=TOTALS, ties=TIES, log=print,
               first_range=mt.FIRST_RANGE, block_bytes=pbs.DEFAULT_BLOCK):
    """src: the keyword arguments of `sources` but parts, counts_pc, totals and log."""
    out_dir, record, blocks = Path(out_dir), Path(record), Path(blocks)
    code = own_code()
    log(f"MAKE_T334_CODE {json.dumps(code)}")
    if record.exists():
        stop(f"{record} exists; nothing is overwritten")
    rows_total = sum(totals)
    out, tmp = out_dir / OUT, out_dir / PART
    if not out_dir.is_dir():
        check_out(out_dir, 0)
    lock = open(record.parent / "build.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stop(f"another build holds {record.parent / 'build.lock'}; not started")
    if record.exists():
        stop(f"{record} exists; nothing is overwritten")
    for p in (out, tmp, blocks):
        if p.exists():
            log(f"MAKE_T334_REMOVE_LEFTOVER {p.name} (no {record.name}: an earlier build stopped before its record)")
            p.unlink()
    check_out(out_dir, rows_total * mt.REC)
    if rows_total != full_rec["rows"] or sum(p[3]["rows"] for p in parts) != rows_total:
        stop("the residues' rows are not full_thin.bin's")
    z, zinfo = sources(parts, counts_pc, totals=totals, log=log, **src)
    h = {k: hashlib.sha256() for k in ("av", "dk_full", "av_r01", "av_r0")}
    h_res = [hashlib.sha256() for _ in range(mt.MOD)]
    st, st_first, diff = mt.Stats(), mt.Stats(), [Diff() for _ in range(mt.MOD)]
    n_out, n_res, t0 = 0, [0] * mt.MOD, time.time()
    with open(tmp, "xb") as f:
        for g, part in enumerate(parts):
            res, d, a, dk, av = make_part(g, part, z, counts_pc[g], full_rec["keep"])
            if not (np.array_equal(av[:, :32], dk[:, :32]) and np.array_equal(av[:, 34:], dk[:, 34:])):
                stop(f"part {g}: more than the score differs")
            f.write(av)
            h["av"].update(av)
            h["dk_full"].update(dk)
            h["av_r01"].update(np.ascontiguousarray(av[res <= 1]))
            sd, sa = mt.scores(dk), mt.scores(av)
            for r in range(mt.MOD):
                m = res == r
                b = np.ascontiguousarray(av[m])
                h_res[r].update(b)
                if r == 0:
                    h["av_r0"].update(b)
                n_res[r] += int(m.sum())
                diff[r].add(d[m], a[m], sd[m], sa[m])
            st.add(sa)
            room = first_range - st_first.n
            if room > 0:
                st_first.add(sa[:room])
            n_out += len(av)
            if g % 8 == 7:                               # the written pages out of memory (the desktop stays responsive)
                f.flush()
                os.fdatasync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            if g % 20 == 0:
                log(f"MAKE_T334_PROGRESS {g + 1}/{len(parts)} parts rows_out={n_out} {time.time() - t0:.0f}s")
        f.flush()
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if n_out != rows_total or n_res != list(totals):
        stop(f"{n_out} rows {n_res}, not {rows_total} {list(totals)}")
    sha = {k: v.hexdigest() for k, v in h.items()}
    for k, want in ties.items():
        if sha[k] != want:
            stop(f"{k}: the rows hash {sha[k][:12]}, not the recorded {want[:12]}")
    if sha["av"] == sha["dk_full"]:
        stop("the AV file is the DK file")
    log(f"MAKE_T334_WRITTEN rows={n_out} sha256={sha['av']} ties=ok {time.time() - t0:.0f}s")
    os.link(tmp, out)
    os.unlink(tmp)
    os.chmod(out, 0o444)                                 # as dk_full.bin
    try:                                                 # one read back: the whole sha256 and the trainer's block list
        b = pbs.make(out, blocks, block_bytes=block_bytes, expect_sha256=sha["av"])
    except (ValueError, RuntimeError) as e:
        stop(f"{out} read back is not what was written: {e}")
    if own_code() != code:
        stop("the code changed while the file was built")
    rec = dict(task="task334",
               rule=dict(residues=list(range(mt.MOD)), mod=mt.MOD, keep=list(full_rec["keep"]), k=mt.K, mate_cp=m8.MATE,
                         scale=m8.SCALE, clamp=m8.CLAMP, order="full_thin.bin's order (= dk_full.bin's)",
                         note="AV: rint(((d + a) / 2) / k), |d| >= mate_cp keeps d; a = clip(rint(600 z), +-clamp)"),
               file=dict(file=str(out), rows=n_out, sha256=sha["av"], size=b["size"],
                         **{x: v for x, v in st.out().items() if x != "rows"},
                         first_range_rows=st_first.n, first_range_var=st_first.out()["target_var"]),
               blocks=dict(file=str(blocks), sha256=mt.sha_file(blocks), block_bytes=b["block_bytes"],
                           n=len(b["blocks"])),
               ties={k: sha[k] for k in ties}, residue_rows=n_res, residue_sha256=[x.hexdigest() for x in h_res],
               residue_values=[x.out() for x in diff],
               source=dict(full_sha256=full_rec["sha256"], full_rows=full_rec["rows"], runs=runs_info, parts=len(parts),
                           parts_list_sha256=rr.parts_list_sha(parts), z=zinfo),
               code=code, seconds=round(time.time() - t0, 1), at=time.strftime("%F %T"))
    write_json(record, rec)
    log(f"MAKE_T334_DONE rows={n_out} sha256={sha['av']} blocks={len(b['blocks'])} {time.time() - t0:.0f}s")
    return rec


def real():
    full_rec = json.loads((DATA / mt.FULL_REC).read_text())
    if full_rec.get("file") != "full_thin.bin" or full_rec.get("keep") != [939355, 1000000] or full_rec["rows"] != ROWS:
        stop("full.json is not Task 294's record of the thinned file")
    runs = [(r, DATA / d) for r, d in mt.RUNS]
    info = mt.run_info(runs, full_rec["sha256"])
    parts = mt.parts_of(runs, full_rec["rows"], {r: v["fp"] for r, v in info.items()})
    src = dict(z0=Z0, z_home=Z_HOME, inspect_dir=INSPECT, quar=QUAR, manifest6=MANIFEST6, k6=K6, k7=K7,
               t328_run=rr.T328_RUN)
    return full_rec, info, parts, counts_of(COUNTS, parts), src


def build():
    if not OUT_DIR.is_symlink():
        stop(f"{OUT_DIR} is not a link (to the external disk); not writing 128 GB on the data disk")
    full_rec, info, parts, counts_pc, src = real()
    build_core(parts, info, full_rec, src, counts_pc, OUT_DIR, RECORD, BLOCKS, log=lambda m: print(m, flush=True))


def pread_rows(path, lo, n):
    with open(path, "rb") as f:
        b = os.pread(f.fileno(), n * mt.REC, lo * mt.REC)
        os.posix_fadvise(f.fileno(), lo * mt.REC, len(b), os.POSIX_FADV_DONTNEED)
    if len(b) != n * mt.REC:
        stop(f"{path}: short read at row {lo}")
    return np.frombuffer(b, np.uint8).reshape(-1, mt.REC)


def probe_core(ids, parts, counts_pc, z, keep, dk_full, av_r01, log=print):
    """The named parts made in memory and compared byte by byte: with dk_full.bin's same rows (equal but for the two
    score bytes; the DK rows equal whole), and the rows of residues 0 and 1 with Task 332's av.bin. Nothing written."""
    for g in ids:
        res, d, a, dk, av = make_part(g, parts[g], z, counts_pc[g], keep)
        ref = pread_rows(dk_full, parts[g][3]["src_lo"], len(av))
        if not np.array_equal(dk, ref):
            stop(f"probe part {g}: the DK rows are not dk_full.bin's")
        if not (np.array_equal(av[:, :32], ref[:, :32]) and np.array_equal(av[:, 34:], ref[:, 34:])):
            stop(f"probe part {g}: a position differs from dk_full.bin's")
        mine = av[res <= 1]
        lo = sum(c[0] + c[1] for c in counts_pc[:g])
        if not np.array_equal(mine, pread_rows(av_r01, lo, len(mine))):
            stop(f"probe part {g}: the rows of residues 0 and 1 are not Task 332's av.bin's")
        cnt = np.bincount(res, minlength=mt.MOD).tolist()
        if cnt != list(counts_pc[g]):
            stop(f"probe part {g}: residue rows {cnt}")
        log(f"MAKE_T334_PROBE part={g} rows={len(av)} dk_full=same residues01={len(mine)}=same residue_rows={cnt} "
            f"changed_scores={int(np.sum(mt.scores(av) != mt.scores(ref)))}")


def probe():
    full_rec, _, parts, counts_pc, src = real()
    log = lambda m: print(m, flush=True)  # noqa: E731
    z, _ = sources(parts, counts_pc, totals=TOTALS, log=log, **src)
    probe_core(PROBE_PARTS, parts, counts_pc, z, full_rec["keep"], DK_FULL, AV_R01, log)
    log(f"MAKE_T334_PROBE_OK parts={list(PROBE_PARTS)}")


def record_problems(rec, code=None, out=OUT_DIR / OUT, blocks=BLOCKS, rows=ROWS, totals=TOTALS, ties=TIES):
    """Why the record is not this task's finished file; [] if it is (sizes, sha256 of the small files; no big read)."""
    bad = []
    f, b = rec.get("file") or {}, rec.get("blocks") or {}
    r = rec.get("rule") or {}
    if (r.get("k"), r.get("mate_cp"), r.get("mod"), r.get("residues"), r.get("scale"), r.get("clamp")) != \
            (mt.K, m8.MATE, mt.MOD, list(range(mt.MOD)), m8.SCALE, m8.CLAMP):
        bad.append("rule")
    if rec.get("ties") != dict(ties) or rec.get("residue_rows") != list(totals) or f.get("rows") != rows:
        bad.append("ties, residue rows or rows")
    out = Path(out)
    if Path(f.get("file") or "/").resolve() != out.resolve() or not out.is_file() or \
            out.stat().st_size != rows * mt.REC or len(f.get("sha256") or "") != 64:
        bad.append(f"{out}: missing, moved or not {rows} rows")
    x = rr.read_json(blocks) or {}
    if not Path(blocks).is_file() or mt.sha_file(blocks) != b.get("sha256"):
        bad.append(f"{blocks}: missing or changed")
    elif (x.get("format"), x.get("sha256"), x.get("size"), Path(x.get("file") or "/").resolve()) != \
            (pbs.FORMAT, f.get("sha256"), rows * mt.REC, out.resolve()):
        bad.append(f"{blocks}: not this file's list")
    if rec.get("code") != (code or own_code()):
        bad.append("made by other code")
    return bad


def check():
    rec = rr.read_json(RECORD)
    bad = [f"{RECORD} is missing or unreadable"] if rec is None else record_problems(rec)
    print(f"MAKE_T334_CHECK {'ok' if not bad else bad}")
    sys.exit(1 if bad else 0)


# ---------------------------------------------------------------- selftest (made-up data)
def home_settings(residue, total):
    """A home residue's run.json settings as Task 331 writes them (real_settings with Task 328's value)."""
    v328 = rr.value_of(json.loads(rr.T328_RUN.read_text()))
    real_fn = rr.rl.settings
    rr.rl.settings = lambda *a: {k: v328[k] for k in rr.VALUE_KEYS}
    try:
        return rr.real_settings(None, None, None, dict(fp="t328fp"))(residue, total)
    finally:
        rr.rl.settings = real_fn


def fake(td, rng, keep, n_pre=40000, part=2600):
    """A made-up full file, its DL parts, and the eight residues' values in the real directories' forms."""
    pre = rng.integers(0, 256, size=(n_pre, mt.REC), dtype=np.uint8)
    full = pre[mt.third_hash(mt.second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
    n = len(full)
    dl = rng.integers(-32000, 32001, n)
    dl[:3] = [32000, -32000, 29999]
    relab = mt.with_scores(full, dl)
    parts = []
    for run, lo0, hi0 in (("r1", 0, 4 * part), ("r2", 4 * part, n)):
        (td / run).mkdir()
        for k, lo in enumerate(range(lo0, hi0, part)):
            hi = min(lo + part, hi0)
            p = td / run / f"part_{k:04d}.bin"
            p.write_bytes(relab[lo:hi].tobytes())
            parts.append((run, k, p, dict(part=k, src_lo=lo, src_hi=hi, rows=hi - lo,
                                          sha256=hashlib.sha256(relab[lo:hi].tobytes()).hexdigest())))
    counts = [rr.part_counts(p.read_bytes()) for _, _, p, _ in parts]
    totals = tuple(sum(c[r] for c in counts) for r in range(mt.MOD))
    t328 = json.loads(rr.T328_RUN.read_text())
    v328 = rr.value_of(t328)
    zall = {}

    def save(d, r, fp_of, gs):
        """Part records and z files of residue r for the parts gs (fp_of(g) = the settings fp they carry)."""
        d.mkdir(parents=True, exist_ok=True)
        recs = {}
        for g in gs:
            run, k, p, rec = parts[g]
            rows = np.frombuffer(p.read_bytes(), np.uint8).reshape(-1, mt.REC)
            kr = rows[(mt.position_hash(rows) % np.uint64(mt.MOD)) == np.uint64(r)]
            z = rng.normal(0, 3, len(kr)).astype("<f4")
            zall[(r, g)] = z
            (d / f"z_{g:04d}.f32").write_bytes(z.tobytes())
            zr = dict(part=g, run=run, run_part=k, src_lo=rec["src_lo"], src_hi=rec["src_hi"], rows=int(len(kr)),
                      src_part_sha256=rec["sha256"], kept_sha256=hashlib.sha256(kr.tobytes()).hexdigest(),
                      z_sha256=hashlib.sha256(z.tobytes()).hexdigest(), settings_fp=fp_of(g), canary=dict(mean=0., max=0),
                      values=dict(corr_a_d=0.95, flip_absd200=0.035, mean_abs_a=1550.0))
            if r:
                zr["residue"] = r
            zr["self_sha256"] = rr.rl.self_sha(zr)
            (d / f"z_{g:04d}.json").write_text(json.dumps(zr))
            recs[g] = zr
        return recs

    def parts_sha(recs):
        lst = [[g, recs[g]["rows"], recs[g]["kept_sha256"], recs[g]["z_sha256"]] for g in sorted(recs)]
        return hashlib.sha256(json.dumps(lst).encode()).hexdigest()
    every = range(len(parts))
    st0 = dict(model_sha256=m8.AOBA_MODEL_SHA, plan_sha256=m8.AOBA_PLAN_SHA, scale=600.0, clamp=30000)
    fp0 = hashlib.sha256(json.dumps(st0, sort_keys=True).encode()).hexdigest()[:16]
    r0 = save(td / "z0", 0, lambda g: fp0, every)
    (td / "z0/run.json").write_text(json.dumps(dict(st0, fp=fp0, at="t")))
    (td / "z0/done.json").write_text(json.dumps(dict(settings_fp=fp0, parts=len(parts), rows=totals[0],
                                                     parts_sha256=parts_sha(r0))))
    for r in HOME_RES:
        st = home_settings(r, totals[r])
        fp, d = rr.settings_fp(st), td / f"home/res{r}"
        x = save(d, r, lambda g, fp=fp: fp, every)
        (d / "run.json").write_text(json.dumps(dict(st, fp=fp, at="t")))
        dj = dict(settings_fp=fp, parts=len(parts), rows=totals[r], parts_sha256=parts_sha(x), residue=r, at="t")
        (d / "done.json").write_text(json.dumps(dj))
        (td / f"inspect_res{r}.json").write_text(json.dumps(dict(
            verdict="PASS", problems=[], rows=totals[r], parts_sha256=dj["parts_sha256"], settings_fp=fp)))

    def kaggle(d, r, run_parts):
        (d / "runs").mkdir(parents=True)
        lines, recs = ["\t".join(["at"] * 12)], {}
        for i, (name, gs) in enumerate(run_parts.items()):
            s = dict({k: v328[k] for k in KAGGLE_KEYS}, wrapper_value_sha256=rr.WRAPPER_VALUE_SHA,
                     task="task331_kaggle", place="kaggle", run=name, residue=r,
                     engine_sha256=f"engine{i:010d}xyz")
            fp = rr.h16(s)
            (d / "runs" / f"{name}.json").write_text(json.dumps(dict(settings=s, settings_fp=fp)))
            x = save(d, r, lambda g, fp=fp: fp, gs)
            for g, zr in x.items():
                lines.append("\t".join(map(str, ["t", name, g, zr["rows"], zr["z_sha256"], zr["kept_sha256"], fp,
                                                 s["engine_sha256"][:16], 0.95, 0.035, 1550.0, 0])))
            recs.update(x)
        (d / "done.tsv").write_text("\n".join(lines) + "\n")
        return recs
    kg = [g for g in every if g % 3 != 1]
    k6 = kaggle(td / "k6", 6, {"b01": kg[:2], "b02": kg[2:]})
    st6 = home_settings(6, totals[6])
    fp6 = rr.settings_fp(st6)
    h6 = save(td / "fill6/res6", 6, lambda g: fp6, [g for g in every if g % 3 == 1])
    al = {**k6, **h6}
    entries = [dict(part=g, place="kaggle" if g in k6 else "home", dir=str(td / ("k6" if g in k6 else "fill6/res6")),
                    **{x: al[g][x] for x in ("settings_fp", "rows", "kept_sha256", "z_sha256", "src_part_sha256",
                                             "self_sha256")}) for g in every]
    man = dict(residue=6, parts=len(parts), rows=totals[6], parts_sha256=parts_sha(al), entries=entries,
               home=dict(settings_fp=fp6, value_fp=rr.value_fp(t328)))
    man["self_sha256"] = rr.rl.self_sha(man)
    (td / "man6.json").write_text(json.dumps(man))
    kaggle(td / "k7", 7, {"a01": [0, 2], "a02": [g for g in every if g not in (0, 2)]})
    src = dict(z0=td / "z0", z_home=td / "home", inspect_dir=td, quar=td / "quarantine", manifest6=td / "man6.json",
               k6=td / "k6", k7=td / "k7", t328_run=rr.T328_RUN)
    return relab, parts, counts, totals, src, zall


def selftest():
    t_start = time.time()
    rng = np.random.default_rng(334)
    keep = [7, 10]
    quiet = lambda m: None  # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        relab, parts, counts, totals, src, zall = fake(td, rng, keep)
        n = len(relab)
        assert min(totals) > 1000 and sum(totals) == n and len(parts) >= 8
        full_rec = dict(rows=n, sha256="f" * 64, keep=keep)
        # the expected file, made another way: a placed row by row from each part's and residue's z in order
        res = (mt.position_hash(relab) % np.uint64(mt.MOD)).astype(np.int64)
        gpart = np.concatenate([np.full(p[3]["rows"], g) for g, p in enumerate(parts)])
        at, a = {}, np.empty(n, np.int64)
        for i in range(n):
            key = (int(res[i]), int(gpart[i]))
            j = at.get(key, 0)
            at[key] = j + 1
            a[i] = max(-30000, min(30000, int(np.rint(600.0 * float(zall[key][j])))))
        d = mt.scores(relab).astype(np.int64)
        want_s = [int(d[i]) if abs(d[i]) >= 30000 else int(np.rint((int(d[i]) + int(a[i])) / 2 / 1.75)) for i in range(n)]
        want = mt.with_scores(relab, np.array(want_s))
        dk = mt.with_scores(relab, mt.scaled(d))
        sh = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()  # noqa: E731
        ties = dict(dk_full=sh(dk), av_r01=sh(want[res <= 1]), av_r0=sh(want[res == 0]))
        out = td / "out"
        out.mkdir()
        args = dict(parts=parts, runs_info={}, full_rec=full_rec, src=src, counts_pc=counts, totals=totals, ties=ties,
                    log=quiet, first_range=500, block_bytes=4096)
        rec = build_core(out_dir=out, record=td / "data.json", blocks=td / "b.json", **args)
        got = np.fromfile(out / OUT, np.uint8).reshape(-1, mt.REC)
        assert np.array_equal(got, want) and not (out / PART).exists()
        assert np.array_equal(got[:, :32], relab[:, :32]) and np.array_equal(got[:, 34:], relab[:, 34:])
        assert rec["residue_rows"] == list(totals) and rec["file"]["sha256"] == sh(want) and rec["ties"] == ties
        assert rec["residue_sha256"][7] == sh(want[res == 7]) and rec["file"]["first_range_rows"] == 500
        q = 1 / (1 + np.exp(-mt.scores(got[:500]).astype(np.float64) / 600))
        assert abs(rec["file"]["first_range_var"] - q.var()) < 1e-12
        # the record's check, and the block list as the trainer uses it
        chk = dict(out=out / OUT, blocks=td / "b.json", rows=n, totals=totals, ties=ties)
        assert record_problems(rec, **chk) == [], record_problems(rec, **chk)
        bs = pbs.load_all(str(td / "b.json"))[(out / OUT).resolve()]
        assert bs.sha256 == sh(want) and bs.verify(100, 1500)[0] > 1
        for mutate in (lambda x: x["ties"].update(av_r01="0" * 64), lambda x: x["rule"].update(k=2.0),
                       lambda x: x["file"].update(rows=1), lambda x: x["blocks"].update(sha256="0" * 64),
                       lambda x: x["code"].update({"make_t334.py": "0"}), lambda x: x["residue_rows"].reverse()):
            bad = json.loads(json.dumps(rec))
            mutate(bad)
            assert record_problems(bad, **chk), "a wrong record passed"
        # probe: the same parts against a dk_full file and Task 332's file; a different byte is found
        (td / "dk.bin").write_bytes(dk.tobytes())
        (td / "r01.bin").write_bytes(want[res <= 1].tobytes())
        z, _ = sources(parts, counts, totals=totals, log=quiet, **src)
        seen = []
        probe_core((0, 3, len(parts) - 1), parts, counts, z, keep, td / "dk.bin", td / "r01.bin", seen.append)
        assert len(seen) == 3 and all("dk_full=same" in x for x in seen)
        for name, word in (("dk.bin", "dk_full.bin's"), ("r01.bin", "Task 332's")):
            b = bytearray((td / name).read_bytes())
            b[7] ^= 1
            (td / "x.bin").write_bytes(bytes(b))
            try:
                probe_core((0,), parts, counts, z, keep, td / ("x.bin" if name == "dk.bin" else "dk.bin"),
                           td / ("x.bin" if name == "r01.bin" else "r01.bin"), quiet)
                raise AssertionError(f"probe passed: {name}")
            except SystemExit as e:
                assert word in str(e), e

        def fails(why, word, **kw):
            o = td / f"o_{why}"
            o.mkdir(exist_ok=True)
            (td / f"w_{why}").mkdir(exist_ok=True)
            a_ = dict(args, out_dir=o, record=td / f"w_{why}/data.json", blocks=td / f"w_{why}/b.json")
            a_.update(kw)
            try:
                build_core(**a_)
            except SystemExit as e:
                assert word in str(e), (why, str(e))
                assert not Path(a_["record"]).exists() or why == "again"
                return
            raise AssertionError(f"build passed: {why}")
        fails("again", "exists", record=td / "data.json")
        for k in ties:
            fails(f"tie_{k}", f"{k}: the rows hash", ties=dict(ties, **{k: "0" * 64}))
        fails("totals", "residue totals", totals=(totals[0] + 1, totals[1] - 1, *totals[2:]))
        fails("keep", "keep rule", full_rec=dict(full_rec, keep=[3, 10]))
        fails("mount", "not mounted", out_dir=Path("/mnt/no-such-mount-334/x"))
        fails("nodir", "not a directory", out_dir=td / "nowhere")

        def with_file(path, data, why, word):
            good = Path(path).read_bytes()
            Path(path).write_bytes(data(good) if callable(data) else data)
            try:
                fails(why, word)
            finally:
                Path(path).write_bytes(good)
        flip = lambda b: b[:-1] + bytes([b[-1] ^ 1])  # noqa: E731

        def edit(**kw):
            return lambda b: json.dumps(dict(json.loads(b), **kw)).encode()
        with_file(td / "home/res3/z_0002.f32", flip, "zhome", "residue 3 not done")
        with_file(td / "z0/z_0001.f32", flip, "z0", "z_0001.f32 is not its record")
        with_file(td / "fill6/res6/z_0001.f32", flip, "z6h", "z_0001.f32 is not its record")
        with_file(td / "k6/z_0000.f32", flip, "z6k", "z_0000.f32 is not its record")
        with_file(td / "k7/z_0002.f32", flip, "z7", "FILL6_KAGGLE_BAD")
        with_file(td / "man6.json", edit(rows=1), "man", "FILL6_MANIFEST_BAD")
        with_file(td / "inspect_res2.json", edit(verdict="OUTLIERS"), "ins", "not a PASS")
        with_file(td / "inspect_res2.json", edit(parts_sha256="0" * 64), "ins2", "not about today's")
        with_file(td / "r1/part_0001.bin", flip, "dl", "is not its record")
        (td / "quarantine/res4/x").mkdir(parents=True)
        os.utime(td / "quarantine/res4/x", (time.time() + 9, time.time() + 9))
        fails("quar", "a quarantine newer")
        shutil.rmtree(td / "quarantine")
        # a Kaggle run of other settings (its own fp right): refused
        v328 = rr.value_of(json.loads(rr.T328_RUN.read_text()))
        assert kaggle_settings(td / "k7", v328).keys() == {"a01", "a02"}
        good = (td / "k7/runs/a01.json").read_text()
        for key, val in (("scale", 500.0), ("wrapper_value_sha256", "0" * 64), ("settings_fp", "0" * 16)):
            j = json.loads(good)
            if key == "settings_fp":
                j[key] = val
            else:
                j["settings"][key] = val
                j["settings_fp"] = rr.h16(j["settings"])       # the changed settings' own fp
            (td / "k7/runs/a01.json").write_text(json.dumps(j))
            try:
                kaggle_settings(td / "k7", v328)
                raise AssertionError(f"other Kaggle settings passed: {key}")
            except SystemExit as e:
                assert key in str(e), e
        (td / "k7/runs/a01.json").write_text(good)
        jz = td / "k7/z_0002.json"                          # residue 7 short of a part
        keepj = jz.read_text()
        tsv = (td / "k7/done.tsv").read_text()
        jz.unlink()
        (td / "k7/done.tsv").write_text("\n".join(x for x in tsv.splitlines() if x.split("\t")[2] != "2") + "\n")
        fails("short7", "residue 7 has")
        jz.write_text(keepj)
        (td / "k7/done.tsv").write_text(tsv)
        # leftovers of a stopped build are removed and the build is the same; a second build under the lock stops
        (td / "left").mkdir()
        (td / "wl").mkdir()
        for name in (OUT, PART):
            (td / "left" / name).write_bytes(b"left")
        again = build_core(out_dir=td / "left", record=td / "wl/data.json", blocks=td / "wl/b.json", **args)
        assert again["file"]["sha256"] == rec["file"]["sha256"]
        (td / "w_lock").mkdir()
        held = open(td / "w_lock/build.lock", "a")
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fails("lock", "another build")
        held.close()
    assert sum(TOTALS) == ROWS
    print(f"MAKE_T334_SELFTEST ok rows={n} parts={len(parts)} ({time.time() - t_start:.1f} s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "check", "probe", "selftest"])
    a_ = p.parse_args()
    {"build": build, "check": check, "probe": probe, "selftest": selftest}[a_.cmd]()
