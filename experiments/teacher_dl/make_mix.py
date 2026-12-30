#!/usr/bin/env python3
"""Task 297: half and half of the current data de-duplicated and cut at 3000 (Task 293's BT, slice_both.bin) and Task
295's DK (the DL Suisho 15b rows with the scores divided by 1.75), HALF rows of each, in two files of HALF rows
(reports/task297_mix.md).

    source scripts/env.sh
    nice -n 19 taskset -c 12-15 $VENV_PY -I experiments/teacher_dl/make_mix.py build   # once: the two files, mix.json
    $VENV_PY -I experiments/teacher_dl/make_mix.py selftest                            # no data needed

build takes HALF rows (367,712,500 = 23 of the trainer's ranges) from BT and HALF from the two DK files read as one
stream, each uniformly at random (a seeded generator per side; how many in each block of BLOCK rows is drawn from the
hypergeometric distribution, so the total is exact), each side in its file order. It writes them interleaved row by
row (BT, DK, BT, DK, ...), so every training range holds both halves in equal numbers, and cuts the stream into two
files of HALF rows. Every input is hashed as it is read and must be the recorded file (Task 293's both.json for BT,
Task 295's dl.json for DK); every output is read back for its sha256, and work/task297/mix.json is written last. A
stop before the record removes what this build made.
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
import make_cut  # noqa: E402
import make_dk  # noqa: E402

REC = 40
BLOCK = 4_000_000
SEED = 20261125                 # default_rng([SEED, 0]) chooses BT's rows, default_rng([SEED, 1]) DK's
HALF = 23 * 15_987_500          # rows from each side = rows per output file (23 of the trainer's ranges)
DD_ROWS = 425_445_554           # Task 293's slice_both.bin (BT; the name DD_ROWS is kept for the first side)
DK_ROWS = (488_964_981, 488_964_981)
OUT = "work/task297"
RECORD = f"{OUT}/mix.json"
DD_RECORD = "work/task293/both.json"
DD_DIR = "work/task293"
DK_RECORD = "work/task295/dl.json"
NAMES = (f"{OUT}/mx/mix_bt_dk175_001.bin", f"{OUT}/mx/mix_bt_dk175_002.bin")


def chosen(paths, rows, k, rng, h, block=None):
    """The k rows of the files (read as one stream, in order) chosen uniformly at random, yielded block by block as
    (n, 40) uint8 arrays in file order. h[i] gets every byte read of file i."""
    block = block or BLOCK
    total = sum(rows)
    k_left, n_left = k, total
    for p, n, hf in zip(paths, rows, h, strict=True):
        if os.path.getsize(p) != n * REC:
            raise SystemExit(f"MAKE_MIX: {p} is not {n} rows")
        with open(p, "rb") as f:
            lo = 0
            while lo < n:
                hi = min(n, lo + block)
                buf = f.read((hi - lo) * REC)
                hf.update(buf)
                take = make_cut.rk_drop(rng, hi - lo, k_left, n_left)     # True = the rows taken (exact total k)
                k_left -= int(take.sum())
                n_left -= hi - lo
                try:
                    os.posix_fadvise(f.fileno(), lo * REC, (hi - lo) * REC, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                yield np.frombuffer(buf, np.uint8).reshape(-1, REC)[take]
                lo = hi
    if k_left:
        raise SystemExit(f"MAKE_MIX: {k_left} rows left to take")


class Split:
    """Writes a stream of rows into files of `each` rows (as .part, renamed when all are full)."""

    def __init__(self, paths, each):
        self.paths, self.each, self.i, self.n = list(paths), each, 0, 0
        self.parts = [p.with_suffix(".part") for p in self.paths]
        self.h = [hashlib.sha256() for _ in self.paths]
        self.f = open(self.parts[0], "wb")

    def write(self, rows):
        while len(rows):
            if self.i >= len(self.paths):
                raise SystemExit("MAKE_MIX: more rows than the files hold")
            room = self.each - self.n
            b = rows[:room].tobytes()
            self.f.write(b)
            self.h[self.i].update(b)
            self.n += min(room, len(rows))
            rows = rows[room:]
            if self.n == self.each:
                self.f.flush()
                os.fsync(self.f.fileno())
                self.f.close()
                self.i, self.n = self.i + 1, 0
                if self.i < len(self.paths):
                    self.f = open(self.parts[self.i], "wb")

    def finish(self):
        """Read every .part back (sha256 and size) and make it read-only, then rename them all: a stop before the
        renames leaves only .part files, and the renames and the record follow each other closely (gpt-6.2-sol b2 mid)."""
        if self.i != len(self.paths):
            raise SystemExit(f"MAKE_MIX: file {self.i + 1} of {len(self.paths)} has {self.n} rows of {self.each}")
        for t, h in zip(self.parts, self.h):
            if make_dk.file_sha(t) != h.hexdigest() or os.path.getsize(t) != self.each * REC:
                raise SystemExit(f"MAKE_MIX: {t} read back differs from what was written")
            os.chmod(t, 0o444)
        try:
            for t, p in zip(self.parts, self.paths):
                os.replace(t, p)
        except BaseException:              # a failed rename: no output left under a final name (gpt-6.2-sol r1 mid 1)
            for p in self.paths:
                p.unlink(missing_ok=True)
            raise
        return [x.hexdigest() for x in self.h]

    def drop(self):
        try:                                   # a failed close must not keep the .part files (gpt-6.2-sol b1 mid 2)
            if not self.f.closed:
                self.f.close()
        except OSError:
            pass
        for t in self.parts:
            t.unlink(missing_ok=True)


def interleave(a_iter, b_iter, out):
    """Rows of a and b, alternately (a first), until both run out together; returns the rows written."""
    a, b = np.empty((0, REC), np.uint8), np.empty((0, REC), np.uint8)
    a_done = b_done = False
    n = 0
    while True:
        while not a_done and (len(a) <= len(b) or b_done):    # a side that ran out: the other is read to its end
            x = next(a_iter, None)
            if x is None:
                a_done = True
            else:
                a = np.concatenate([a, x])
        while not b_done and (len(b) < len(a) or a_done):
            x = next(b_iter, None)
            if x is None:
                b_done = True
            else:
                b = np.concatenate([b, x])
        m = min(len(a), len(b))
        if m:
            o = np.empty((2 * m, REC), np.uint8)
            o[0::2], o[1::2] = a[:m], b[:m]
            out.write(o)
            n += 2 * m
            a, b = a[m:], b[m:]
        if a_done and b_done:
            if len(a) or len(b):
                raise SystemExit(f"MAKE_MIX: the sides do not end together ({len(a)} / {len(b)} rows left)")
            return n


def mix(dd_paths, dd_rows, dk_paths, dk_rows, out_paths, half, seed, block=None, check=None):
    """The whole pass; returns (rows written, sha256 of each BT file read, of each DK file read, of each output)."""
    hd, hk = [hashlib.sha256() for _ in dd_paths], [hashlib.sha256() for _ in dk_paths]
    out = Split(out_paths, half)
    try:
        n = interleave(chosen(dd_paths, dd_rows, half, np.random.default_rng([seed, 0]), hd, block),
                       chosen(dk_paths, dk_rows, half, np.random.default_rng([seed, 1]), hk, block), out)
        if n != 2 * half:
            raise SystemExit(f"MAKE_MIX: wrote {n} rows, expected {2 * half}")
        if check:                              # the inputs' sha256 against the records, before any final name exists
            check([x.hexdigest() for x in hd], [x.hexdigest() for x in hk])
        shas = out.finish()
    except BaseException:
        out.drop()
        raise
    return n, [x.hexdigest() for x in hd], [x.hexdigest() for x in hk], shas


def inputs(data):
    both = json.loads((data / DD_RECORD).read_text(encoding="utf-8"))
    dkrec = json.loads((data / DK_RECORD).read_text(encoding="utf-8"))
    dd = dict(file=f"{DD_DIR}/{both['both']['file']}", rows=both["both"]["rows"], sha256=both["both"]["sha256"])
    dk = [dict(f) for f in dkrec["dk"]["files"]]
    if (dd["rows"] != DD_ROWS or [f["rows"] for f in dk] != list(DK_ROWS) or dkrec["dk"]["k"] != make_dk.K
            or dkrec["dk"]["mate_cp"] != make_dk.MATE_CP):
        raise SystemExit(f"MAKE_MIX: {DD_RECORD} / {DK_RECORD} are not Task 293's BT / Task 295's DK")
    return dd, dk


def build(data):
    import fcntl
    (data / OUT).mkdir(parents=True, exist_ok=True)
    lock = open(data / OUT / "make_mix.lock", "w")
    try:                                       # a second build stops before it touches any output (gpt-6.2-sol b1 mid 1)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("MAKE_MIX: another build holds the lock; not started")
    try:
        _build(data)
    finally:
        lock.close()


def _build(data):
    rec_path = data / RECORD
    if rec_path.exists():
        raise SystemExit(f"MAKE_MIX: {rec_path} exists; the files are made once")
    dd, dk = inputs(data)
    outs = [data / p for p in NAMES]
    if any(p.exists() for p in outs):
        raise SystemExit(f"MAKE_MIX: {outs} exist without the record; remove by hand and build again")
    outs[0].parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    made = []
    try:
        def check(sd, sk):
            if sd != [dd["sha256"]] or sk != [f["sha256"] for f in dk]:
                raise SystemExit(f"MAKE_MIX: the files read ({[x[:12] for x in sd + sk]}) are not the records'")
        n, sd, sk, shas = mix([data / dd["file"]], [dd["rows"]], [data / f["file"] for f in dk], [f["rows"] for f in dk],
                              outs, HALF, SEED, check=check)
        made += outs                           # (read back as .part in Split.finish)
        print(f"MAKE_MIX rows={n} files={[p.name for p in outs]} sha256={shas} {time.time() - t0:.0f}s", flush=True)
        _publish(rec_path, dd, dk, [dict(file=NAMES[i], rows=HALF, sha256=s) for i, s in enumerate(shas)])
    except BaseException:
        for p in made:
            p.unlink(missing_ok=True)
        rec_path.with_suffix(".tmp").unlink(missing_ok=True)
        raise
    print(f"MAKE_MIX_DONE {rec_path}", flush=True)


def _publish(rec_path, dd, dk, files):
    record = dict(mx=files, half=HALF, seed=SEED, from_bt=dd, from_dk=dk, k=make_dk.K, mate_cp=make_dk.MATE_CP,
                  rule=f"HALF rows of BT and HALF of DK (the two files as one stream), each uniformly at random in its "
                       f"order (default_rng([seed, 0]) / ([seed, 1]), hypergeometric per block of {BLOCK}), interleaved "
                       f"row by row BT first, cut into two files of HALF rows", at=time.strftime("%F %T"))
    tmp = rec_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    os.link(tmp, rec_path)
    try:                                   # the record is out: a leftover .tmp must not remove the files (r1 mid 1)
        os.unlink(tmp)
    except OSError as e:
        print(f"MAKE_MIX_TMP_LEFT {tmp}: {e}", flush=True)


def selftest():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        a = rng.integers(0, 256, size=(1000, REC), dtype=np.uint8)
        a[:, 0] = 1                                                   # side marks
        k1, k2 = rng.integers(0, 256, size=(700, REC), dtype=np.uint8), rng.integers(0, 256, size=(700, REC), dtype=np.uint8)
        k1[:, 0] = k2[:, 0] = 2
        a[:, 1:5] = np.arange(1000, dtype="<u4").view(np.uint8).reshape(-1, 4)          # row numbers (order checks)
        k1[:, 1:5] = np.arange(700, dtype="<u4").view(np.uint8).reshape(-1, 4)
        k2[:, 1:5] = np.arange(700, 1400, dtype="<u4").view(np.uint8).reshape(-1, 4)
        for n_, x in (("a.bin", a), ("k1.bin", k1), ("k2.bin", k2)):
            (d / n_).write_bytes(x.tobytes())
        half = 700
        outs = [d / "o1.bin", d / "o2.bin"]
        n, sd, sk, shas = mix([d / "a.bin"], [1000], [d / "k1.bin", d / "k2.bin"], [700, 700], outs, half, 7, block=97)
        assert n == 1400 and sd == [hashlib.sha256(a.tobytes()).hexdigest()]
        assert sk == [hashlib.sha256(k1.tobytes()).hexdigest(), hashlib.sha256(k2.tobytes()).hexdigest()]
        o = np.concatenate([np.frombuffer(p.read_bytes(), np.uint8).reshape(-1, REC) for p in outs])
        assert [p.stat().st_size for p in outs] == [half * REC] * 2
        assert shas == [hashlib.sha256(p.read_bytes()).hexdigest() for p in outs]
        assert (o[0::2, 0] == 1).all() and (o[1::2, 0] == 2).all()       # BT, DK, BT, DK, ...
        ia = o[0::2, 1:5].copy().view("<u4").ravel()
        ik = o[1::2, 1:5].copy().view("<u4").ravel()
        assert len(ia) == len(ik) == half and (np.diff(ia.astype(int)) > 0).all() and (np.diff(ik.astype(int)) > 0).all()
        assert (o[0::2] == a[ia]).all() and (o[1::2] == np.concatenate([k1, k2])[ik]).all()   # the rows themselves
        assert 0.3 < (ik < 700).mean() < 0.7                                  # both DK files are drawn from
        assert not any(d.glob("*.part"))
        first = [p.read_bytes() for p in outs]                                # the same seed: the same files
        for p in outs:
            p.unlink()
        mix([d / "a.bin"], [1000], [d / "k1.bin", d / "k2.bin"], [700, 700], outs, half, 7, block=97)
        assert [p.read_bytes() for p in outs] == first
        for p in outs:
            p.unlink()
        try:                                                                  # a side too short: stop, nothing left
            mix([d / "a.bin"], [1000], [d / "k1.bin"], [700], outs, half + 1, 7, block=97)
            raise AssertionError("a short side passed")
        except SystemExit:
            pass
        assert not any(d.glob("*.part")) and not any(p.exists() for p in outs)
        real = os.replace                                                     # the second rename fails: nothing left
        calls = []
        def flaky(a_, b_):
            calls.append(b_)
            if len(calls) == 2:
                raise OSError("made-up rename failure")
            return real(a_, b_)
        os.replace = flaky
        try:
            mix([d / "a.bin"], [1000], [d / "k1.bin", d / "k2.bin"], [700, 700], outs, half, 7, block=97)
            raise AssertionError("a failed rename passed")
        except OSError:
            pass
        finally:
            os.replace = real
        assert not any(d.glob("*.part")) and not any(p.exists() for p in outs)
        class BadClose:                                                       # close() fails: the .part files still go
            def __init__(self, f):                                            # (gpt-6.2-sol b1 mid 2, b2 low)
                self.f = f
                self.closed = False
            def close(self):
                self.f.close()
                raise OSError("made-up close failure")
        sp = Split(outs, half)
        sp.write(np.zeros((half + 3, REC), np.uint8))
        sp.f = BadClose(sp.f)
        sp.drop()
        assert not any(d.glob("*.part")) and not any(p.exists() for p in outs)
        try:                                                                  # a wrong row count: stop
            mix([d / "a.bin"], [999], [d / "k1.bin", d / "k2.bin"], [700, 700], outs, half, 7, block=97)
            raise AssertionError("a wrong row count passed")
        except SystemExit as e:
            assert "is not 999 rows" in str(e)
        assert not any(d.glob("*.part")) and not any(p.exists() for p in outs)
        build_selftest(d, a, k1, k2)
    print("MAKE_MIX_SELFTEST ok")


def build_selftest(d, a, k1, k2):
    """build on a made-up data root: the record and the two files; a wrong recorded sha256 of the second DK file
    stops it with nothing of the build left; a record that cannot be written leaves nothing either."""
    global HALF, DD_ROWS, DK_ROWS
    old = (HALF, DD_ROWS, DK_ROWS)
    try:
        HALF, DD_ROWS, DK_ROWS = 700, len(a), (len(k1), len(k2))
        def root(name, dk2_sha=None):
            r = d / name
            (r / DD_DIR).mkdir(parents=True)
            (r / DD_DIR / "slice_both.bin").write_bytes(a.tobytes())
            (r / DD_RECORD).write_text(json.dumps(dict(both=dict(file="slice_both.bin", rows=len(a),
                                                                   sha256=hashlib.sha256(a.tobytes()).hexdigest()))), encoding="utf-8")
            (r / "work/task295/dk").mkdir(parents=True)
            files = []
            for i, k in enumerate((k1, k2), 1):
                (r / f"work/task295/dk/k{i}.bin").write_bytes(k.tobytes())
                files.append(dict(file=f"work/task295/dk/k{i}.bin", rows=len(k), sha256=hashlib.sha256(k.tobytes()).hexdigest()))
            if dk2_sha:
                files[1]["sha256"] = dk2_sha
            (r / DK_RECORD).write_text(json.dumps(dict(dk=dict(files=files, k=make_dk.K, mate_cp=make_dk.MATE_CP))), encoding="utf-8")
            return r
        r = root("ok")
        build(r)
        got = json.loads((r / RECORD).read_text(encoding="utf-8"))
        assert [f["file"] for f in got["mx"]] == list(NAMES) and [f["rows"] for f in got["mx"]] == [700, 700]
        assert all(make_dk.file_sha(r / f["file"]) == f["sha256"] for f in got["mx"]) and got["seed"] == SEED
        assert got["from_bt"]["rows"] == len(a) and got["from_bt"]["file"] == "work/task293/slice_both.bin" and [f["rows"] for f in got["from_dk"]] == [len(k1), len(k2)]
        try:
            build(r)
            raise AssertionError("a second build passed")
        except SystemExit as e:
            assert "made once" in str(e)
        import fcntl                                    # another build holds the lock: stop, nothing touched
        r = root("locked")
        held = open(r / OUT / "make_mix.lock", "w") if (r / OUT).mkdir(parents=True, exist_ok=True) is None else None
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            build(r)
            raise AssertionError("a second build passed the lock")
        except SystemExit as e:
            assert "holds the lock" in str(e)
        finally:
            held.close()
        assert not (r / OUT / "mx").exists() and not (r / RECORD).exists()
        r = root("bad", "0" * 64)
        try:
            build(r)
            raise AssertionError("a wrong DK sha256 passed")
        except SystemExit as e:
            assert "not the records'" in str(e)
        assert not any((r / OUT / "mx").iterdir()) and not (r / RECORD).exists()
        r = root("nopub")
        (r / RECORD).with_suffix(".tmp").mkdir(parents=True)
        try:
            build(r)
            raise AssertionError("a build without its record passed")
        except OSError:
            pass
        assert not any((r / OUT / "mx").iterdir()) and not (r / RECORD).exists()
    finally:
        HALF, DD_ROWS, DK_ROWS = old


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
