#!/usr/bin/env python3
"""Task 328: the training files of the comparison (reports/task328_teacher_avg.md §12.4), the same rows in the same
order (Task 311's: full_thin.bin's rows whose position hash is 0 mod 8) with only the score differing:

    DK  DL Suisho 15b's value / 1.75 (make_t311.py's rule; its sha256 must be Task 311's DK, b00a39c3...)
    AV  round_half_even(((d + a) / 2) / 1.75), d = DL's raw value, a = clip(rint(600 z), +-30000) the AobaZero value
        (relabel_aoba.py); rows with |d| >= 30000 (mate) keep d
    AZ  (only with --with-az) make_t311.scaled(a): a / 1.75 by the same rule (|a| = 30000 kept)

    source scripts/env.sh
    nice -n 19 taskset -c <CPUs> $VENV_PY -I experiments/teacher_aoba/make_t328.py build [--with-az]
    $VENV_PY -I experiments/teacher_aoba/make_t328.py selftest          # made-up data, seconds

build reads the DL relabel's 640 parts in full_thin.bin's order (make_t311.run_info / parts_of: the runs' records,
the parts cover the file once; each part's sha256 against its record) and, part by part, the AobaZero relabel's
z_GGGG.f32 (relabel_aoba.py's output; its done.json must be there, each z file's sha256 and the kept rows' sha256 must
be its record's, its settings fp the run's). Every kept row must pass full.json's keep rule. The files are written
as .part, read back and checked, then named; work/task328/data.json last (rows, sha256, the target win rate's mean and
variance of each file and of its first 15,987,500 rows, the sources). An existing data.json stops it; without one,
leftovers of a stopped build are removed and the build starts again from the beginning (one build at a time: a lock).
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
import make_t311 as mt  # noqa: E402

DATA = mt.DATA
RELABEL = DATA / "work/task328/relabel"
OUT_DIR, RECORD = DATA / "work/task328/data", DATA / "work/task328/data.json"
DK_SHA_T311 = "b00a39c3abc738256092dd98064f401b4e7b5c868da45417c413286a50dab426"
ROWS_T311 = 399_648_336
SCALE, CLAMP, MATE = 600.0, 30000, mt.MATE_CP
AOBA_MODEL_SHA = "c461f465eb513f67f79aba60952c85b84f026418ed67c04fec5548bfbac7e744"   # aoba_probe.MODEL_SHA
AOBA_PLAN_SHA = "8c058916093924856257273ba803481b9b7fa4028c8f8903e293e0315caffa70"    # relabel_aoba.PLAN_SHA


def to_a(z):
    """aoba_probe.to_a: clip(rint(600 z), +-30000) (copied: aoba_probe imports nothing heavy, but keep this tool
    independent of the GPU tool; selftest compares them)."""
    return np.clip(np.rint(SCALE * z.astype(np.float64)), -CLAMP, CLAMP).astype(np.int64)


def av_scores(d, a):
    """AV of the pre-registration: |d| >= 30000 keeps d, else rint(((d + a) / 2) / 1.75) (round half to even)."""
    d = d.astype(np.int64)
    a = a.astype(np.int64)
    out = np.where(np.abs(d) >= MATE, d, np.rint((d + a) / 2.0 / mt.K).astype(np.int64))
    return out.astype("<i2")


def z_parts(relabel, n_parts):
    """The AobaZero relabel's records, checked: done.json there, every part's record with the run's fp."""
    relabel = Path(relabel)
    if not (relabel / "done.json").exists() or not (relabel / "run.json").exists():   # code s2 r3 low 1
        raise SystemExit(f"MAKE_T328: the AobaZero relabel is not done ({relabel}/done.json is missing)")
    run = json.loads((relabel / "run.json").read_text())
    done = json.loads((relabel / "done.json").read_text())
    if run.get("model_sha256") != AOBA_MODEL_SHA or run.get("plan_sha256") != AOBA_PLAN_SHA:   # code s2 r2 low 1
        raise SystemExit("MAKE_T328: the AobaZero relabel's model / plan are not the pre-recorded ones")
    if run.get("scale") != SCALE or run.get("clamp") != CLAMP:          # stats s2 r1 low 4
        raise SystemExit(f"MAKE_T328: the AobaZero relabel's scale / clamp {run.get('scale')} / {run.get('clamp')} are "
                         f"not {SCALE} / {CLAMP}")
    fp = hashlib.sha256(json.dumps({k: v for k, v in run.items() if k not in ("at", "fp")}, sort_keys=True)
                        .encode()).hexdigest()[:16]
    if run.get("fp") != fp:                                            # code s2 r1 mid 2: the settings as recorded
        raise SystemExit(f"MAKE_T328: the AobaZero relabel's run.json is not its own settings' fp ({run.get('fp')} != {fp})")
    if done.get("settings_fp") != fp or done.get("parts") != n_parts:
        raise SystemExit("MAKE_T328: the AobaZero relabel's done.json is not its run's (fp or parts)")
    recs = []
    for g in range(n_parts):
        r = json.loads((relabel / f"z_{g:04d}.json").read_text())
        own = hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "self_sha256"}, sort_keys=True)
                             .encode()).hexdigest()                    # relabel_aoba.self_sha
        if r.get("part") != g or r.get("settings_fp") != fp or r.get("self_sha256") != own:
            raise SystemExit(f"MAKE_T328: z_{g:04d}.json is not part {g} of the run (or was changed after writing)")
        recs.append(r)
    if sum(r["rows"] for r in recs) != done.get("rows"):
        raise SystemExit("MAKE_T328: the parts' rows do not add up to done.json's")
    lst = [[r["part"], r["rows"], r["kept_sha256"], r["z_sha256"]] for r in recs]
    if hashlib.sha256(json.dumps(lst).encode()).hexdigest() != done["parts_sha256"]:
        raise SystemExit("MAKE_T328: the part records are not the ones done.json lists")
    return run, done, recs


def build_core(runs, full_rec, relabel, out_dir, record, with_az=False, dk_sha=DK_SHA_T311, total=ROWS_T311,
               code_sha=mt.CODE_SHA, model_sha=mt.MODEL_SHA, log=print, first_range=mt.FIRST_RANGE):
    out_dir, record, relabel = Path(out_dir), Path(record), Path(relabel)
    if record.exists():
        raise SystemExit(f"MAKE_T328: {record} exists; nothing is overwritten")
    names = {"DK": "dk.bin", "AV": "av.bin", **({"AZ": "az.bin"} if with_az else {})}
    paths = {k: out_dir / n for k, n in names.items()}
    parts_tmp = {k: p.with_suffix(".part") for k, p in paths.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / "build.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"MAKE_T328: another build holds {out_dir / 'build.lock'}; not started")
    if record.exists():
        raise SystemExit(f"MAKE_T328: {record} exists; nothing is overwritten")
    for p in out_dir.iterdir():           # leftovers of a stopped build (any of the three names, either suffix)
        if p.name in {n for n in ("dk.bin", "av.bin", "az.bin")} | {n.replace(".bin", ".part") for n in
                                                                   ("dk.bin", "av.bin", "az.bin")}:
            log(f"MAKE_T328_REMOVE_LEFTOVER {p.name} (no {record.name}: an earlier build stopped before its record)")
            p.unlink()
    info = mt.run_info(runs, full_rec["sha256"], code_sha, model_sha)
    parts = mt.parts_of(runs, full_rec["rows"], {r: v["fp"] for r, v in info.items()})
    zrun, zdone, zrecs = z_parts(relabel, len(parts))
    keep_t, keep_d = (np.uint64(x) for x in full_rec["keep"])
    h_out = {k: hashlib.sha256() for k in names}
    st = {k: mt.Stats() for k in names}
    st_first = {k: mt.Stats() for k in names}
    n_out, mate_rows, t0 = 0, 0, time.time()
    diff = {"sum_abs_av_dk": 0.0}
    da = dict(n=0, s=0.0, sa=0.0, sx=0.0, sy=0.0, sxx=0.0, syy=0.0, sxy=0.0, flip=0, n200=0)   # a vs d (|d| < mate)
    files = {k: open(p, "xb") for k, p in parts_tmp.items()}
    try:
        for g, (run, k, path, rec) in enumerate(parts):
            raw = path.read_bytes()
            if len(raw) != rec["rows"] * mt.REC or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
                raise SystemExit(f"MAKE_T328: {path} is not its record (size or sha256)")
            rows = np.frombuffer(raw, np.uint8).reshape(-1, mt.REC)
            sel = (mt.position_hash(rows) % np.uint64(mt.MOD)) == np.uint64(mt.RESIDUE)
            kept = np.ascontiguousarray(rows[sel])
            if not np.all(mt.third_hash(mt.second_hash(kept)) % keep_d < keep_t):
                raise SystemExit(f"MAKE_T328: a kept row of part {g} fails full.json's keep rule")
            zr = zrecs[g]
            if (zr["run"], zr["run_part"], zr["src_lo"], zr["rows"]) != (run, k, rec["src_lo"], len(kept)) \
                    or zr["src_part_sha256"] != rec["sha256"] \
                    or hashlib.sha256(kept.tobytes()).hexdigest() != zr["kept_sha256"]:
                raise SystemExit(f"MAKE_T328: part {g}'s rows are not the AobaZero relabel's (range, count or sha256)")
            zb = (relabel / f"z_{g:04d}.f32").read_bytes()
            if hashlib.sha256(zb).hexdigest() != zr["z_sha256"] or len(zb) != 4 * len(kept):
                raise SystemExit(f"MAKE_T328: z_{g:04d}.f32 is not its record")
            a = to_a(np.frombuffer(zb, "<f4"))
            d = mt.scores(kept)
            out = {"DK": mt.with_scores(kept, mt.scaled(d)), "AV": mt.with_scores(kept, av_scores(d, a))}
            if with_az:
                out["AZ"] = mt.with_scores(kept, mt.scaled(a))
            for name, arr in out.items():
                b = arr.tobytes()
                files[name].write(b)
                h_out[name].update(b)
                st[name].add(mt.scores(arr))
                room = first_range - st_first[name].n
                if room > 0:
                    st_first[name].add(mt.scores(arr[:room]))
            diff["sum_abs_av_dk"] += float(np.abs(mt.scores(out["AV"]).astype(np.int64)
                                                  - mt.scores(out["DK"]).astype(np.int64)).sum())
            nm = np.abs(d.astype(np.int64)) < MATE
            x, y = a[nm].astype(np.float64), d[nm].astype(np.float64)
            da["n"] += int(nm.sum())
            da["s"] += float((x - y).sum())
            da["sa"] += float(np.abs(x - y).sum())
            for key, v in (("sx", x.sum()), ("sy", y.sum()), ("sxx", (x * x).sum()), ("syy", (y * y).sum()),
                           ("sxy", (x * y).sum())):
                da[key] += float(v)
            m200 = np.abs(d.astype(np.int64)) >= 200
            da["n200"] += int(m200.sum())
            da["flip"] += int(np.sum(np.sign(a[m200]) != np.sign(d.astype(np.int64)[m200])))
            n_out += len(kept)
            mate_rows += int(np.sum(np.abs(d.astype(np.int64)) >= MATE))
            if g % 40 == 0:
                log(f"MAKE_T328_PROGRESS {g + 1}/{len(parts)} parts rows_out={n_out} {time.time() - t0:.0f}s")
        for f in files.values():
            f.flush()
            os.fsync(f.fileno())
    finally:
        for f in files.values():
            f.close()
    if n_out != total:
        raise SystemExit(f"MAKE_T328: {n_out} rows, not {total}")
    shas = {k: h.hexdigest() for k, h in h_out.items()}
    if shas["DK"] != dk_sha:
        raise SystemExit(f"MAKE_T328: dk.bin's sha256 {shas['DK'][:12]} is not Task 311's DK {dk_sha[:12]}")
    for k, p in parts_tmp.items():
        if p.stat().st_size != n_out * mt.REC or mt.sha_file(p) != shas[k]:
            raise SystemExit(f"MAKE_T328: {p} read back is not what was written")
    if len(set(shas.values())) != len(shas):
        raise SystemExit("MAKE_T328: two files are the same")
    for k, p in parts_tmp.items():
        os.link(p, paths[k])
        os.unlink(p)
    rec = dict(task="task328",
               rule=dict(residue=mt.RESIDUE, mod=mt.MOD, keep=full_rec["keep"], k=mt.K, mate_cp=MATE, scale=SCALE,
                         clamp=CLAMP, note="DK: rint(d / k) (|d| >= mate_cp kept); AV: rint(((d + a) / 2) / k), |d| >= "
                                           "mate_cp keeps d; AZ: rint(a / k) (|a| >= mate_cp kept); a = clip(rint(600 "
                                           "z), +-clamp)"),
               files={k: dict(file=str(paths[k].relative_to(DATA)) if DATA in paths[k].parents else str(paths[k]),
                              rows=n_out, sha256=shas[k], **{x: v for x, v in st[k].out().items() if x != "rows"},
                              first_range_rows=st_first[k].n, first_range_var=st_first[k].out()["target_var"])
                      for k in names},
               source=dict(full_sha256=full_rec["sha256"], full_rows=full_rec["rows"], runs=info, parts=len(parts),
                           aoba_settings_fp=zrun["fp"], aoba_parts_sha256=zdone["parts_sha256"],
                           aoba_model_sha256=zrun.get("model_sha256"), aoba_plan_sha256=zrun.get("plan_sha256")),
               dk_is_task311=True, mate_rows_dl=mate_rows, a_vs_d=a_vs_d(da), mean_abs_av_minus_dk=diff["sum_abs_av_dk"] / n_out,
               seconds=round(time.time() - t0, 1), at=time.strftime("%F %T"))
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(tmp, record)
    os.unlink(tmp)
    log(f"MAKE_T328_DONE rows={n_out} " + " ".join(f"{k.lower()}={v[:12]}" for k, v in shas.items()))
    return rec


def a_vs_d(da):
    """Description (§12.7): the AobaZero value a against DL's d over the rows with |d| < mate (600 x logit scale)."""
    n = da["n"]
    if not n:
        return None
    cov = da["sxy"] / n - (da["sx"] / n) * (da["sy"] / n)
    vx, vy = da["sxx"] / n - (da["sx"] / n) ** 2, da["syy"] / n - (da["sy"] / n) ** 2
    return dict(rows=n, mean_a_minus_d=da["s"] / n, mean_abs_a_minus_d=da["sa"] / n,
                corr=cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else None,
                sign_flip_absd200=da["flip"] / da["n200"] if da["n200"] else None)


def build(with_az):
    full_rec = json.loads((DATA / mt.FULL_REC).read_text())
    if full_rec.get("file") != "full_thin.bin" or full_rec.get("keep") != [939355, 1000000]:
        raise SystemExit("MAKE_T328: full.json is not Task 294's record of the thinned file")
    return build_core([(r, DATA / d) for r, d in mt.RUNS], full_rec, RELABEL, OUT_DIR, RECORD, with_az,
                      log=lambda m: print(m, flush=True))


def selftest():
    sys.path.insert(0, str(HERE))
    rng = np.random.default_rng(328)
    keep = (7, 10)
    quiet = lambda m: None  # noqa: E731
    # the AV rule on hand-made values
    d = np.array([100, 101, -100, 32000, -32000, 29999, 0, 3, 1])
    a = np.array([100, 100, 300, -5000, 5000, 30000, -30000, 4, 2])
    assert av_scores(d, a).tolist() == [57, 57, 57, 32000, -32000, 17143, -8571, 2, 1], av_scores(d, a).tolist()
    # 100.5 / 1.75 = 57.43; 29999.5 / 1.75 = 17142.57; -15000 / 1.75 = -8571.4; 3.5 / 1.75 = 2; 1.5 / 1.75 = 0.86.
    # (d + a) is an integer, so (d + a) / 3.5 is never exactly half way: the rounding has no ties.
    assert to_a(np.array([0.0, 1.0, -1.0, 60.0, 0.00083333], np.float32)).tolist() == [0, 600, -600, 30000, 0]
    try:
        import aoba_probe as ap
        zz = rng.normal(0, 3, 1000).astype(np.float32)
        assert np.array_equal(ap.to_a(zz).astype(np.int64), to_a(zz))
    except ImportError:
        pass
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pre = rng.integers(0, 256, size=(12000, mt.REC), dtype=np.uint8)
        full = pre[mt.third_hash(mt.second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
        n = len(full)
        full = mt.with_scores(full, rng.integers(-3000, 3000, n))
        dl = rng.integers(-32000, 32001, n)
        dl[:4] = [32000, -32000, 29999, 7]
        relab = mt.with_scores(full, dl)
        full_rec = dict(rows=n, sha256=hashlib.sha256(full.tobytes()).hexdigest(), keep=list(keep))
        runs, parts, part = [], [], 900
        for run, lo0, hi0 in (("r1", 0, 4000), ("r2", 4000, n)):
            rd = td / run
            rd.mkdir()
            for k, lo in enumerate(range(lo0, hi0, part)):
                hi = min(lo + part, hi0)
                (rd / f"part_{k:04d}.bin").write_bytes(relab[lo:hi].tobytes())
                rec = dict(part=k, src_lo=lo, src_hi=hi, rows=hi - lo, settings_fp="f" + run,
                           sha256=hashlib.sha256(relab[lo:hi].tobytes()).hexdigest())
                (rd / f"part_{k:04d}.json").write_text(json.dumps(rec))
                parts.append((run, k, lo, hi))
            (rd / "run.json").write_text(json.dumps(dict(src_record_sha256=full_rec["sha256"], model_sha256="m",
                                                         code_sha256="c" + run, scale=600.0, fp="f" + run, at="t")))
            runs.append((run, rd))
        # a made-up AobaZero relabel in relabel_aoba.py's record format
        zd = td / "z"
        zd.mkdir()
        zst = dict(model_sha256=AOBA_MODEL_SHA, plan_sha256=AOBA_PLAN_SHA, scale=600.0, clamp=30000)
        zfp = hashlib.sha256(json.dumps(zst, sort_keys=True).encode()).hexdigest()[:16]
        (zd / "run.json").write_text(json.dumps(dict(zst, fp=zfp, at="t")))
        lst, zs_all = [], []
        for g, (run, k, lo, hi) in enumerate(parts):
            rows = relab[lo:hi]
            sel = (mt.position_hash(rows) % np.uint64(mt.MOD)) == 0
            kept = rows[sel]
            z = rng.normal(0, 3, len(kept)).astype("<f4")
            z[:1] = 80.0 if g == 0 else z[:1]                  # clamped to +30000
            zs_all.append(z)
            (zd / f"z_{g:04d}.f32").write_bytes(z.tobytes())
            r = dict(part=g, run=run, run_part=k, src_lo=lo, src_hi=hi, rows=int(len(kept)),
                     src_part_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                     kept_sha256=hashlib.sha256(kept.tobytes()).hexdigest(),
                     z_sha256=hashlib.sha256(z.tobytes()).hexdigest(), settings_fp=zfp)
            r["self_sha256"] = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
            (zd / f"z_{g:04d}.json").write_text(json.dumps(r))
            lst.append([g, r["rows"], r["kept_sha256"], r["z_sha256"]])
        (zd / "done.json").write_text(json.dumps(dict(settings_fp=zfp, parts=len(parts), rows=sum(x[1] for x in lst),
                                                      parts_sha256=hashlib.sha256(json.dumps(lst).encode()).hexdigest())))
        sel_all = (mt.position_hash(relab) % np.uint64(mt.MOD)) == 0
        kept_all = relab[sel_all]
        total = len(kept_all)
        d_all = mt.scores(kept_all)
        a_all = to_a(np.concatenate(zs_all))
        want_dk = mt.with_scores(kept_all, mt.scaled(d_all)).tobytes()
        dk_sha = hashlib.sha256(want_dk).hexdigest()
        cs = {"r1": "cr1", "r2": "cr2"}
        args = dict(runs=runs, full_rec=full_rec, relabel=zd, code_sha=cs, model_sha="m", log=quiet, dk_sha=dk_sha,
                    total=total)
        rec = build_core(out_dir=td / "out", record=td / "data.json", with_az=True, **args)
        got = {k: (td / "out" / f"{k.lower()}.bin").read_bytes() for k in ("DK", "AV", "AZ")}
        assert got["DK"] == want_dk
        assert got["AV"] == mt.with_scores(kept_all, av_scores(d_all, a_all)).tobytes()
        assert got["AZ"] == mt.with_scores(kept_all, mt.scaled(a_all)).tobytes()
        for k in ("AV", "AZ"):                                    # only the two score bytes differ from DK
            x = np.frombuffer(got[k], np.uint8).reshape(-1, mt.REC)
            y = np.frombuffer(got["DK"], np.uint8).reshape(-1, mt.REC)
            assert np.array_equal(x[:, :32], y[:, :32]) and np.array_equal(x[:, 34:], y[:, 34:])
        assert rec["files"]["AV"]["rows"] == total and 0 < rec["files"]["AV"]["target_var"] < 0.25
        assert json.loads((td / "data.json").read_text()) == rec
        nm = np.abs(d_all.astype(np.int64)) < 30000
        assert abs(rec["a_vs_d"]["mean_a_minus_d"] - float(np.mean(a_all[nm] - d_all[nm]))) < 1e-6
        assert abs(rec["a_vs_d"]["corr"] - float(np.corrcoef(a_all[nm], d_all[nm])[0, 1])) < 1e-9
        # without AZ: two files; the DK sha256 must be Task 311's (here: the made-up one)
        r2 = build_core(out_dir=td / "o2", record=td / "d2.json", **args)
        assert sorted(r2["files"]) == ["AV", "DK"] and r2["files"]["AV"]["sha256"] == rec["files"]["AV"]["sha256"]

        def fails(why, **kw):
            a_ = dict(args, out_dir=td / f"o_{why}", record=td / f"r_{why}.json")
            a_.update(kw)
            try:
                build_core(**a_)
            except SystemExit as e:
                assert "MAKE_T328" in str(e) or "MAKE_T311" in str(e), e
                return str(e)
            raise AssertionError(f"build passed: {why}")
        assert "Task 311's DK" in fails("dksha", dk_sha="0" * 64)
        assert "exists" in fails("again", out_dir=td / "out", record=td / "data.json")
        assert "rows, not" in fails("total", total=total + 1)
        z3 = zd / "z_0003.f32"
        good = z3.read_bytes()
        z3.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        assert "is not its record" in fails("ztamper")
        z3.write_bytes(good)
        j = zd / "z_0002.json"
        jr = json.loads(j.read_text())
        j.write_text(json.dumps({**jr, "kept_sha256": "0" * 64}))
        assert "changed after writing" in fails("klist")
        j.write_text(json.dumps({**jr, "kept_sha256": "0" * 64, "self_sha256": hashlib.sha256(json.dumps(
            {k: v for k, v in {**jr, "kept_sha256": "0" * 64}.items() if k != "self_sha256"}, sort_keys=True)
            .encode()).hexdigest()}))
        assert "done.json lists" in fails("klist2")
        j.write_text(json.dumps(jr))
        dn = json.loads((zd / "done.json").read_text())
        (zd / "done.json").write_text(json.dumps({**dn, "settings_fp": "x"}))
        assert "done.json" in fails("zdone")
        (zd / "done.json").write_text(json.dumps({**dn, "rows": dn["rows"] + 1}))
        assert "add up" in fails("zrows")
        zr_ = json.loads((zd / "run.json").read_text())
        (zd / "run.json").write_text(json.dumps({**zr_, "workers": 3}))
        assert "own settings" in fails("zrun")
        (zd / "run.json").write_text(json.dumps({**zr_, "plan_sha256": "other"}))
        assert "pre-recorded" in fails("zplan")
        (zd / "run.json").write_text(json.dumps(zr_))
        (zd / "done.json").write_text(json.dumps(dn))
        # leftovers of a stopped build are removed, and the build is the same
        (td / "o_left").mkdir()
        for nme in ("av.bin", "dk.part", "az.part"):
            (td / "o_left" / nme).write_bytes(b"left")
        got_l = build_core(out_dir=td / "o_left", record=td / "r_left.json", **args)
        assert got_l["files"]["AV"]["sha256"] == rec["files"]["AV"]["sha256"] and not (td / "o_left/az.part").exists()
        # a second build while one holds the lock
        (td / "o_lock").mkdir()
        held = open(td / "o_lock/build.lock", "a")
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert "another build" in fails("lock", out_dir=td / "o_lock")
        held.close()
    print(f"MAKE_T328_SELFTEST ok rows={total}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "selftest"])
    p.add_argument("--with-az", action="store_true")
    a = p.parse_args()
    build(a.with_az) if a.cmd == "build" else selftest()
