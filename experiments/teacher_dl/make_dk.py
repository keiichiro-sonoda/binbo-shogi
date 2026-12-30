#!/usr/bin/env python3
"""Task 295: the record of the two DL Suisho 15b files and their copy with the scores divided by K (reports/task295_teacher_dl.md).

    source scripts/env.sh
    nice -n 19 taskset -c 4-27 $VENV_PY -I experiments/teacher_dl/make_dk.py build   # once: writes the DK files and dl.json
    $VENV_PY -I experiments/teacher_dl/make_dk.py selftest                           # no data needed

build: reads the two downloaded files (their sha256 must be the Hugging Face LFS values below), writes for each a copy
in which every score s with |s| < MATE_CP becomes rint(s / K) (round half to even) and a score with |s| >= MATE_CP (the
mate values, exactly +-32000 in these files) stays as it is; the other 38 bytes of a row are copied unchanged. Then it
reads every output back for its sha256 and writes work/task295/dl.json: the files' names, rows, sha256, K and the rule.
dl.json is written last (a stop in between leaves no record, and the runner refuses to start without it; the half-made
files are then removed by hand and build run again).
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REC = 40
BLOCK = 4_000_000
K = 1.75          # reports/task295_teacher_dl.md section 3 (tanuki-'s FV_SCALE 28 / 16; the measured mid-range ratio 1.67-1.85)
MATE_CP = 30000   # |score| at or above this is a mate value and is kept
SRC_DIR = "teacher/dlsuisho15b_unique"
OUT_DIR = "work/task295/dk"
RECORD = "work/task295/dl.json"
SOURCES = {  # name: (rows, sha256 = the LFS oid in the dataset's file list, checked at download, report section 1)
    "dlsuisho_unique_001.bin": (488_964_981, "85a0930e4d572e3081ac9c2007a3e4029b3e2be825afe59bd9b2e129a1c606b2"),
    "dlsuisho_unique_002.bin": (488_964_981, "cd05959dbcf8a1b8561b475b54f3b4d1f8a265540ec8d8c97cd4534e7b4dd45a"),
}


def scaled(score, k=K, mate=MATE_CP):
    """int16 scores -> int16 scores divided by k (rint), the mate values kept."""
    s = score.astype(np.int64)
    out = np.where(np.abs(s) >= mate, s, np.rint(s / k).astype(np.int64))
    return out.astype("<i2")


def out_name(name):
    return name.replace(".bin", f"_k{int(round(K * 100))}.bin")


def convert(src, dst):
    """Copy src to dst with the scores scaled; returns (rows, sha256 of src as read, sha256 of dst as written)."""
    n = os.path.getsize(src)
    if n % REC:
        raise SystemExit(f"MAKE_DK: {src} is not a multiple of {REC} bytes")
    n //= REC
    hs, hd = hashlib.sha256(), hashlib.sha256()
    tmp = dst.with_suffix(".part")
    with open(src, "rb") as f, open(tmp, "wb") as g:
        lo = 0
        while lo < n:
            hi = min(n, lo + BLOCK)
            buf = f.read((hi - lo) * REC)
            hs.update(buf)
            rec = np.frombuffer(buf, np.uint8).reshape(-1, REC).copy()
            sc = rec[:, 32:34].copy().view("<i2").ravel()
            rec[:, 32:34] = scaled(sc).view(np.uint8).reshape(-1, 2)
            out = rec.tobytes()
            hd.update(out)
            g.write(out)
            for fd, off in ((f.fileno(), lo * REC), (g.fileno(), lo * REC)):
                try:
                    os.posix_fadvise(fd, off, (hi - lo) * REC, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            lo = hi
        g.flush()
        os.fsync(g.fileno())
    os.replace(tmp, dst)
    return n, hs.hexdigest(), hd.hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 26)
            if not b:
                return h.hexdigest()
            h.update(b)


def build(data):
    rec_path = data / RECORD
    if rec_path.exists():
        raise SystemExit(f"MAKE_DK: {rec_path} exists; the files are made once")
    (data / OUT_DIR).mkdir(parents=True, exist_ok=True)
    dl, dk = [], []
    for name, (rows, sha) in SOURCES.items():
        src, dst = data / SRC_DIR / name, data / OUT_DIR / out_name(name)
        if dst.exists():
            raise SystemExit(f"MAKE_DK: {dst} exists without the record; remove it by hand and run build again")
        t0 = time.time()
        n, got_src, got_dst = convert(src, dst)
        if (n, got_src) != (rows, sha):
            dst.unlink()
            raise SystemExit(f"MAKE_DK: {src} is {n} rows, sha256 {got_src[:12]}; expected {rows}, {sha[:12]}")
        again = file_sha(dst)
        if again != got_dst or os.path.getsize(dst) != rows * REC:
            raise SystemExit(f"MAKE_DK: {dst} read back as {again[:12]}, written as {got_dst[:12]}")
        print(f"MAKE_DK {name} -> {dst.name} rows={n} sha256={got_dst} {time.time() - t0:.0f}s", flush=True)
        dl.append(dict(file=str(Path(SRC_DIR) / name), rows=rows, sha256=sha))
        dk.append(dict(file=str(Path(OUT_DIR) / dst.name), rows=rows, sha256=got_dst))
    record = dict(dl=dict(files=dl), dk=dict(files=dk, k=K, mate_cp=MATE_CP, rule="rint(s / k) if |s| < mate_cp else s",
                                              from_sha256=[d["sha256"] for d in dl]), at=time.strftime("%F %T"))
    tmp = rec_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    os.link(tmp, rec_path)
    os.unlink(tmp)
    print(f"MAKE_DK_DONE {rec_path}", flush=True)


def selftest():
    s = np.array([0, 1, -1, 2, 3, 4158, -4158, 29999, -29999, 30000, -30000, 32000, -32000, 875, -875, 7], "<i2")
    got = scaled(s).tolist()
    want = [0, 1, -1, 1, 2, 2376, -2376, 17142, -17142, 30000, -30000, 32000, -32000, 500, -500, 4]
    assert got == want, got
    assert scaled(np.array([-32768, 32767], "<i2")).tolist() == [-32768, 32767]
    assert out_name("dlsuisho_unique_001.bin") == "dlsuisho_unique_001_k175.bin"
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "a.bin", Path(d) / "b.bin"
        rng = np.random.default_rng(0)
        rec = rng.integers(0, 256, size=(1000, REC), dtype=np.uint8)
        rec[:, 32:34] = rng.integers(-32000, 32001, size=1000).astype("<i2").view(np.uint8).reshape(-1, 2)
        src.write_bytes(rec.tobytes())
        n, hs, hd = convert(src, dst)
        out = np.frombuffer(dst.read_bytes(), np.uint8).reshape(-1, REC)
        assert n == 1000 and hs == hashlib.sha256(src.read_bytes()).hexdigest() and hd == file_sha(dst)
        assert (out[:, :32] == rec[:, :32]).all() and (out[:, 34:] == rec[:, 34:]).all()
        assert (out[:, 32:34].copy().view("<i2").ravel() == scaled(rec[:, 32:34].copy().view("<i2").ravel())).all()
        assert not (Path(d) / "b.part").exists()
    print("MAKE_DK_SELFTEST ok")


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
