#!/usr/bin/env python3
"""Task 296: from Task 295's DK files (the DL Suisho 15b rows with the scores divided by 1.75), the rows whose raw DL
score is at most 3000 in absolute value (CK), and as many rows removed at random instead (RK)
(reports/task296_dl_cut.md).

    source scripts/env.sh
    nice -n 19 taskset -c 12-15 $VENV_PY -I experiments/teacher_dl/make_cut.py build   # once: the four files, cut.json
    $VENV_PY -I experiments/teacher_dl/make_cut.py selftest                            # no data needed

build reads, for each of the two downloaded files, the DL file and its DK file side by side, block by block. Every
DK row must be make_dk.scaled() of the DL row (the other 38 bytes the same), so the DK files are Task 295's rows.
CK keeps the DK rows whose raw DL score s has |s| <= LINE (the mate values +-32000 go too); RK removes, from the same
file, exactly as many rows as CK removes, chosen at random (a seeded generator; how many in each block is drawn
from the hypergeometric distribution, so the total is exact), and keeps the rest. Both keep the file's order.
The counts to remove per file are fixed beforehand (CUT_ROWS, from Task 295's score histograms of the whole files,
report section 2) and checked against what the pass finds. Then every output is read back for its sha256 and
work/task296/cut.json is written last (a stop in between leaves no record; remove the half-made files by hand).
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import make_dk  # noqa: E402

REC = 40
BLOCK = 4_000_000
LINE = 3000                    # |raw DL score| above this is removed in CK (report section 3)
SEED = 20261124                # RK's generator: default_rng([SEED, file index])
OUT = "work/task296"
RECORD = f"{OUT}/cut.json"
DK_RECORD = "work/task295/dl.json"
# name: (rows, rows with |raw score| > LINE) - the second from score_hist_<name>.npy (Task 295's inspection)
CUT_ROWS = {"dlsuisho_unique_001.bin": (488_964_981, 145_359_879),
            "dlsuisho_unique_002.bin": (488_964_981, 145_368_731)}


def ck_name(name):
    return f"{OUT}/ck/{name.replace('.bin', f'_k175_cut{LINE}.bin')}"


def rk_name(name):
    return f"{OUT}/rk/{name.replace('.bin', '_k175_rnd.bin')}"


def rk_drop(rng, n, k_left, n_left):
    """A mask of n rows with True for the rows RK removes: how many from the hypergeometric draw given k_left still
    to remove among n_left rows left, which ones uniformly."""
    k = int(rng.hypergeometric(k_left, n_left - k_left, n)) if 0 < k_left < n_left else (n if k_left >= n_left else 0)
    m = np.zeros(n, bool)
    if k:
        m[rng.choice(n, k, replace=False)] = True
    return m


def split(dl_path, dk_path, ck_path, rk_path, rows, cut, seed_key):
    """One pass over a DL file and its DK file; returns the counts and sha256 of what was read and written."""
    for p in (dl_path, dk_path):
        if os.path.getsize(p) != rows * REC:
            raise SystemExit(f"MAKE_CUT: {p} is not {rows} rows")
    rng = np.random.default_rng(seed_key)
    h = {k: hashlib.sha256() for k in ("dl", "dk", "ck", "rk")}
    tmps = [ck_path.with_suffix(".part"), rk_path.with_suffix(".part")]
    try:
        n_ck, n_rk, k_left = _pass(dl_path, dk_path, tmps, rows, rng, h, cut)
    except BaseException:
        for t in tmps:
            t.unlink(missing_ok=True)
        raise
    if not (n_ck == n_rk == rows - cut and k_left == 0):
        for t in tmps:
            t.unlink()
        raise SystemExit(f"MAKE_CUT: kept CK {n_ck}, RK {n_rk}; expected {rows - cut} each (left to drop {k_left})")
    try:
        os.replace(tmps[0], ck_path)
        os.replace(tmps[1], rk_path)
    except BaseException:                 # nothing under a final name or as a .part (gpt-6.2-sol r1 mid 1, r2 mid 1)
        for t in (ck_path, *tmps):
            t.unlink(missing_ok=True)
        raise
    return n_ck, {k: v.hexdigest() for k, v in h.items()}


def _pass(dl_path, dk_path, tmps, rows, rng, h, cut):
    n_ck = n_rk = lo = 0
    k_left, n_left = cut, rows
    with open(dl_path, "rb") as fl, open(dk_path, "rb") as fk, open(tmps[0], "wb") as gc, open(tmps[1], "wb") as gr:
        while lo < rows:
            hi = min(rows, lo + BLOCK)
            bl, bk = fl.read((hi - lo) * REC), fk.read((hi - lo) * REC)
            h["dl"].update(bl)
            h["dk"].update(bk)
            dl = np.frombuffer(bl, np.uint8).reshape(-1, REC)
            dk = np.frombuffer(bk, np.uint8).reshape(-1, REC)
            raw = dl[:, 32:34].copy().view("<i2").ravel()
            want = make_dk.scaled(raw)
            if not ((dk[:, :32] == dl[:, :32]).all() and (dk[:, 34:] == dl[:, 34:]).all()
                    and (dk[:, 32:34].copy().view("<i2").ravel() == want).all()):
                raise SystemExit(f"MAKE_CUT: {dk_path} rows {lo}..{hi} are not make_dk.scaled() of {dl_path}")
            keep_c = np.abs(raw.astype(np.int32)) <= LINE
            drop_r = rk_drop(rng, hi - lo, k_left, n_left)
            k_left -= int(drop_r.sum())
            n_left -= hi - lo
            oc, orr = dk[keep_c].tobytes(), dk[~drop_r].tobytes()
            gc.write(oc)
            gr.write(orr)
            h["ck"].update(oc)
            h["rk"].update(orr)
            n_ck += int(keep_c.sum())
            n_rk += int((~drop_r).sum())
            for fd, off, ln in ((fl.fileno(), lo * REC, (hi - lo) * REC), (fk.fileno(), lo * REC, (hi - lo) * REC)):
                try:
                    os.posix_fadvise(fd, off, ln, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            lo = hi
        for g in (gc, gr):
            g.flush()
            os.fsync(g.fileno())
    return n_ck, n_rk, k_left


def file_sha(path):
    return make_dk.file_sha(path)


def _build_files(data, dl_files, dk_files, out, made):
    """The four files, in the DL files' order; each made file is put in made as soon as it exists."""
    for i, (fl, fk) in enumerate(zip(dl_files, dk_files, strict=True)):
        name = Path(fl["file"]).name
        rows, cut = CUT_ROWS[name]
        ck, rk = data / ck_name(name), data / rk_name(name)
        if ck.exists() or rk.exists():
            raise SystemExit(f"MAKE_CUT: {ck} or {rk} exists without the record; remove by hand and build again")
        t0 = time.time()
        n, sha = split(data / fl["file"], data / fk["file"], ck, rk, rows, cut, [SEED, i])
        made += [ck, rk]
        if (sha["dl"], sha["dk"]) != (fl["sha256"], fk["sha256"]):
            raise SystemExit(f"MAKE_CUT: {name}: read sha256 {sha['dl'][:12]} / {sha['dk'][:12]} not the record's")
        for p, s in ((ck, sha["ck"]), (rk, sha["rk"])):
            if file_sha(p) != s or os.path.getsize(p) != n * REC:
                raise SystemExit(f"MAKE_CUT: {p} read back differs from what was written")
            os.chmod(p, 0o444)
        print(f"MAKE_CUT {name} rows={rows} kept={n} ck={sha['ck']} rk={sha['rk']} {time.time() - t0:.0f}s", flush=True)
        out["ck"].append(dict(file=ck_name(name), rows=n, sha256=sha["ck"]))
        out["rk"].append(dict(file=rk_name(name), rows=n, sha256=sha["rk"]))


def build(data):
    rec_path = data / RECORD
    if rec_path.exists():
        raise SystemExit(f"MAKE_CUT: {rec_path} exists; the files are made once")
    dkrec = json.loads((data / DK_RECORD).read_text(encoding="utf-8"))
    dl_files, dk_files = dkrec["dl"]["files"], dkrec["dk"]["files"]
    if ([Path(f["file"]).name for f in dl_files] != list(CUT_ROWS) or len(dk_files) != len(dl_files)
            or dkrec["dk"]["k"] != make_dk.K or dkrec["dk"]["mate_cp"] != make_dk.MATE_CP):
        raise SystemExit(f"MAKE_CUT: {DK_RECORD} is not make_dk.py's record of the two files")
    for sub in ("ck", "rk"):
        (data / OUT / sub).mkdir(parents=True, exist_ok=True)
    out, made = dict(ck=[], rk=[]), []
    try:
        _build_files(data, dl_files, dk_files, out, made)
        _publish(rec_path, dl_files, dk_files, out)
    except BaseException:
        for p in made:        # a stop before the record is out: nothing of this build is left (gpt-6.2-sol r1, r2 mid 1)
            p.unlink(missing_ok=True)
        rec_path.with_suffix(".tmp").unlink(missing_ok=True)
        raise
    print(f"MAKE_CUT_DONE {rec_path}", flush=True)


def _publish(rec_path, dl_files, dk_files, out):
    record = dict(**out, line=LINE, seed=SEED, k=make_dk.K, mate_cp=make_dk.MATE_CP,
                  from_dl=[f["sha256"] for f in dl_files], from_dk=[f["sha256"] for f in dk_files],
                  rule=f"CK: DK rows with |raw DL score| <= {LINE}; RK: as many rows removed uniformly at random "
                       f"(default_rng([seed, file index]), hypergeometric per block of {BLOCK})", at=time.strftime("%F %T"))
    tmp = rec_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    os.link(tmp, rec_path)
    os.unlink(tmp)


def selftest():
    assert ck_name("dlsuisho_unique_001.bin") == "work/task296/ck/dlsuisho_unique_001_k175_cut3000.bin"
    assert rk_name("dlsuisho_unique_002.bin") == "work/task296/rk/dlsuisho_unique_002_k175_rnd.bin"
    rng = np.random.default_rng(3)                                  # rk_drop: exact totals, also at the ends
    for rows, k in ((10_000, 0), (10_000, 10_000), (10_000, 3_217), (9_999, 1)):
        left, n_left, tot, lo = k, rows, 0, 0
        while lo < rows:
            n = min(777, rows - lo)
            m = rk_drop(rng, n, left, n_left)
            left -= int(m.sum())
            n_left -= n
            tot += int(m.sum())
            lo += n
        assert tot == k and left == 0, (rows, k, tot)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rng = np.random.default_rng(0)
        n = 5000
        rec = rng.integers(0, 256, size=(n, REC), dtype=np.uint8)
        sc = rng.integers(-5000, 5001, size=n)
        sc[:50] = 32000
        sc[50:60] = -32000
        sc[60:70] = 3000
        sc[70:80] = -3001
        rec[:, 32:34] = sc.astype("<i2").view(np.uint8).reshape(-1, 2)
        dk = rec.copy()
        dk[:, 32:34] = make_dk.scaled(sc.astype("<i2")).view(np.uint8).reshape(-1, 2)
        (d / "dl.bin").write_bytes(rec.tobytes())
        (d / "dk.bin").write_bytes(dk.tobytes())
        cut = int((np.abs(sc) > LINE).sum())
        global BLOCK
        old, BLOCK = BLOCK, 701
        try:
            kept, sha = split(d / "dl.bin", d / "dk.bin", d / "ck.bin", d / "rk.bin", n, cut, [SEED, 0])
            ck = np.frombuffer((d / "ck.bin").read_bytes(), np.uint8).reshape(-1, REC)
            rk = np.frombuffer((d / "rk.bin").read_bytes(), np.uint8).reshape(-1, REC)
            assert kept == n - cut == len(ck) == len(rk)
            assert (ck == dk[np.abs(sc) <= LINE]).all()                 # CK: DK's rows, in order, 3000 kept, mates out
            assert not (np.abs(ck[:, 32:34].copy().view("<i2").ravel()) > 1715).any()
            assert set(map(bytes, rk)) <= set(map(bytes, dk))   # RK: DK's rows, a subset
            pos = np.array([np.flatnonzero((dk == r).all(1))[0] for r in rk])
            assert (np.diff(pos) > 0).all()                              # ... in order
            assert abs(float((np.abs(sc[pos]) > LINE).mean()) - cut / n) < 0.05   # ... not selected by score
            assert sha["ck"] == hashlib.sha256((d / "ck.bin").read_bytes()).hexdigest()
            for p in ("ck.bin", "rk.bin"):                               # the same seed makes the same files
                os.replace(d / p, d / f"first_{p}")
            split(d / "dl.bin", d / "dk.bin", d / "ck.bin", d / "rk.bin", n, cut, [SEED, 0])
            assert all((d / p).read_bytes() == (d / f"first_{p}").read_bytes() for p in ("ck.bin", "rk.bin"))
            bad = dk.copy()                                              # a DK row that is not scaled() of DL: stop
            bad[4000, 32:34] = np.array([7], "<i2").view(np.uint8)
            (d / "bad.bin").write_bytes(bad.tobytes())
            try:
                split(d / "dl.bin", d / "bad.bin", d / "c2.bin", d / "r2.bin", n, cut, [SEED, 0])
                raise AssertionError("a wrong DK row passed")
            except SystemExit as e:
                assert "not make_dk.scaled()" in str(e)
            try:                                                        # a wrong count: stop, nothing left behind
                split(d / "dl.bin", d / "dk.bin", d / "c3.bin", d / "r3.bin", n, cut + 1, [SEED, 0])
                raise AssertionError("a wrong count passed")
            except SystemExit as e:
                assert "expected" in str(e)
            assert not any(d.glob("*.part")) and not (d / "c3.bin").exists()
            build_selftest(d, rec, dk, sc)
        finally:
            BLOCK = old
    print("MAKE_CUT_SELFTEST ok")


def build_selftest(d, rec, dk, sc):
    """build on a made-up data root (gpt-6.2-sol r1 mid 1, 2): the record and the four files; a DK record with a
    file missing stops before anything is made; a stop at the second file leaves nothing of the build."""
    global CUT_ROWS
    old = CUT_ROWS
    cut = int((np.abs(sc) > LINE).sum())
    try:
        CUT_ROWS = {"dlsuisho_unique_001.bin": (len(rec), cut), "dlsuisho_unique_002.bin": (len(rec), cut)}
        def root(name, second_dk_sha=None):
            r = d / name
            files = dict(dl=[], dk=[])
            for kind, arr in (("dl", rec), ("dk", dk)):
                (r / kind).mkdir(parents=True)
                for n in CUT_ROWS:
                    (r / kind / n).write_bytes(arr.tobytes())
                    files[kind].append(dict(file=f"{kind}/{n}", rows=len(arr), sha256=hashlib.sha256(arr.tobytes()).hexdigest()))
            if second_dk_sha:
                files["dk"][1]["sha256"] = second_dk_sha
            (r / "work/task295").mkdir(parents=True)
            (r / DK_RECORD).write_text(json.dumps(dict(dl=dict(files=files["dl"]), dk=dict(files=files["dk"], k=make_dk.K,
                                                                                         mate_cp=make_dk.MATE_CP))), encoding="utf-8")
            return r
        r = root("ok")
        build(r)
        got = json.loads((r / RECORD).read_text(encoding="utf-8"))
        assert [f["rows"] for f in got["ck"] + got["rk"]] == [len(rec) - cut] * 4 and got["line"] == LINE
        assert all((r / f["file"]).stat().st_size == f["rows"] * REC for f in got["ck"] + got["rk"])
        r = root("short")
        x = json.loads((r / DK_RECORD).read_text(encoding="utf-8"))
        x["dk"]["files"] = x["dk"]["files"][:1]
        (r / DK_RECORD).write_text(json.dumps(x), encoding="utf-8")
        try:
            build(r)
            raise AssertionError("a DK record with a file missing passed")
        except SystemExit as e:
            assert "not make_dk.py's record" in str(e)
        assert not (r / OUT / "ck").exists() or not any((r / OUT / "ck").iterdir())
        r = root("bad2", "0" * 64)
        try:
            build(r)
            raise AssertionError("a wrong second DK sha256 passed")
        except SystemExit as e:
            assert "not the record's" in str(e)
        left = [p for sub in ("ck", "rk") for p in (r / OUT / sub).iterdir()]
        assert left == [] and not (r / RECORD).exists(), left
        r = root("nopub")                              # the record cannot be written: nothing left (r2 mid 1)
        (r / RECORD).with_suffix(".tmp").mkdir(parents=True)
        try:
            build(r)
            raise AssertionError("a build without its record passed")
        except OSError:
            pass
        left = [p for sub in ("ck", "rk") for p in (r / OUT / sub).iterdir()]
        assert left == [] and not (r / RECORD).exists(), left
    finally:
        CUT_ROWS = old


def main():
    data = Path(os.environ.get("DATA_ROOT", Path.home() / "binbo-shogi-data"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        selftest()
        build(data)
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
